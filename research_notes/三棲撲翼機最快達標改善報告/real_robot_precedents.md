# Real, built multi-medium flapping-wing robots: precedents and simplest mechanisms (as of 2026-11-28)

Reading conventions used in every section:

- **Status**: `HW` = demonstrated on hardware; `SIM` = simulated; `PROP` = proposed / planned by the authors.
- **Evidence grade**: `[paper]` = I read the paper text (full text or HTML); `[press]` = institutional press release or news article read in full; `[snippet]` = search-result summary only, the page itself was not opened. Treat `[snippet]` numbers as leads to verify, not as facts.
- **Class**: `FLAP` = flapping wing / oscillating foil is the propulsor; `BORROW` = rotor, propeller, jet or fixed-wing machine, included only as a source of borrowable ideas.
- No number below comes from memory. Where a machine named in the brief was not found or not opened in this search, it is listed under Gaps, not filled in.

---

## Q1. Which flapping-wing robots have flown and swum with the same wings, and what air:water flapping-frequency ratio did they use and why?

### Takeaway
Two machines are evidenced as flying and swimming on one pair of flapping wings: the tethered 175 mg Harvard RoboBee hybrid (2017; ~220-300 Hz in air, 9-13 Hz in water, about 20-30:1) and the untethered sub-300 g MIT/EPFL FAAV (Science, July 2026; press reports about 5 Hz swimming and "a similar frequency" flying, i.e. near 1:1, while the paper's abstract says flapping frequency is adjusted between media; the exact values are unresolved). Alcids sit between them at about 2-3:1 (7-11 Hz air, 2-4 Hz water).

### Cited Findings

#### Catalogue A — machines that use the same flapping wings in air and water

| Machine (year, venue) | Mass | Span / size | Flap freq. air / water | Actuators, DOF | Power | Demonstrated (HW) | Not done / failed | Class, grade |
|---|---|---|---|---|---|---|---|---|
| **Harvard RoboBee hybrid aerial-aquatic** (Chen et al., Science Robotics 2017) | 175 mg (paper also states 45 mg per robot half and 70 mg of added components, which do not sum to 175 mg in the text extracted; earlier test body 85 mg) | wingspan not extracted; gas chamber 14 x 6.7 x 4.9 mm | 220-300 Hz air (kinematics compared at 265 Hz) / 9-13 Hz water (swam at 9 and 11 Hz) | a pair of piezoelectric actuators driving two wings through flexure wing hinges (wing pitch is not separately actuated); 300 V operating voltage | Tethered; control computed off-board | Hover; air-to-water entry by falling 2-10 cm onto surfactant-treated water; passively upright-stable swimming (ascent 20 mm/s measured; 80 mm/s mean in simulation at 11 Hz); buoyancy rise by electrolysis gas; combustion take-off at ~2.5 m/s to 37 cm (1.8 m/s with vented chamber, undamaged) | No controlled flight after exit (ballistic, passive landing; landed upright 60% on nylon cloth); water entry fails without surfactant; open-loop swimming only; air and water demos done in separate setups | FLAP, [paper] |
| **FAAV, flapping-wing aerial-aquatic vehicle** (Zufferey, Jeger, Huesser, Ruiz, Lapsansky, Ijspeert, Floreano; Science 393:207-211, 9 July 2026) | "under 300 g" (MIT, EPFL press); "250 g" in secondary coverage | wings tested at 60, 80, 100 cm "wide"; 80 cm most reliable | ~5 Hz in water; flight "at a similar frequency" | One waterproof electric motor driving a crankshaft that flaps both wings; one motorised tail (pitch). Wings flap up-down only, no active twist. | Onboard battery, untethered | Swim almost 1 m/s; fly ~6 m/s; swim up from ~0.5 m depth and leave the water by flapping alone at ~70 deg pitch; tank at EPFL then Lake Geneva | Flap frequency and tail angle pre-programmed per trial (no autonomy described); no turning; untested in waves and wind; no ground locomotion | FLAP, [press] + abstract (open PDF located but the server returned HTTP 429, so the paper text was not read) |
| **Tri-RoboInsect** (Wang et al., UESTC; Microsystems & Nanoengineering 12:324, Sept 2026) | 140 mg (excluding power, control, comms) | 35 mm long, four wings | 93 Hz for take-off; 80-90 Hz drive for surface gliding; no underwater propulsion frequency given | 2 electromagnetic flapping actuators via four-bar linkages + SMA-wire artificial muscles morphing an H-frame (stroke-amplitude control, footpad morphing) | Tethered | Open-loop take-off (lift 120% of weight); open-loop pitch/roll/yaw responses; crawling on land (best at 8 Hz); water-surface gliding at 6.3 mm/s; electrowetting-triggered sinking; posture correction while descending | **No water exit; no propelled swimming** (it sinks and corrects attitude); take-off unstable without feedback; modes shown as separate tests, not one mission | FLAP, [paper, first 100k of 123k characters] |
| **UW RoboFly** (Chukewad et al., arXiv 2001.02320, 2020; submitted to IEEE T-RO) | 74 mg (about 95 mg with water legs) | each wing 13 mm long | lift-off ~140 Hz; ground 60 Hz; water surface 35 Hz | 2 piezoelectric bimorph cantilevers, one per wing | Tethered (desktop amplifiers, motion capture) | Controlled hover and landing; wing-driven ground locomotion and steering; landing on water without breaking the surface film; water-**surface** locomotion ~0.5 cm/s | Never submerged (by design, to keep actuators dry); **could not take off from water** by flapping | FLAP, [paper] |
| **SUSTech aerial-aquatic vehicle with flapping outer wings** (He et al., Biomimetics 9(10):581, 2024) | 4.82 kg | 2 m span, 1.54 m long | water: 0.4 Hz, 0.2 m amplitude; **air: not flapped** (fixed-wing flight on two propellers) | 3 servos per flapping wing section (fin rays + silicone skin) plus a swing servo; 2 brushless motors with propellers | Onboard; underwater control through a tow cable to a surface buoy | Flight to 27.4 m/s; swim 0.47 m/s (symmetric) and 0.92 m/s (diagonal stroke); water exit from ~5 m depth at 75 deg pitch **on propellers**; deep-stall landing on water | Flapping is water-only; flapping efficiency well below simulation (tank 40% vs CFD 57%); tethered to buoy underwater | hybrid: FLAP in water, BORROW in air, [paper] |
| **ZS-Puffin** (arXiv 2508.08690, 2025) | 1.61 kg | 690 mm span, 580 mm long | water: ~2.4 Hz (derived by me from the paper's 2*pi*f = 15 test setting, not stated as Hz); air: rotors | 2 rotors, 3 waterproof servos (wing pitch / thrust vectoring), 1 tail servo | Onboard | Water exit from floating belly-sitter pose in ~3 s on rotors; underwater vectored thrust 0.63 m/s; flapping swim 0.21-0.29 m/s; yaw manoeuvres | Air-to-water entry only a concept figure; flight supported by CFD, no detailed hardware flight data; flapping speed limited by servo torque; pitch oscillation | hybrid: FLAP in water, BORROW in air, [paper] |

Sources for the table rows:
- RoboBee: [Chen et al. 2017, Science Robotics (PDF, read via pdftotext)](https://smrl.mit.edu/wp-content/uploads/2019/10/science_robotics_fly_swim_robobee.pdf); [Harvard SEAS release 2017](https://seas.harvard.edu/news/new-robobee-flies-dives-swims-and-explodes-out-water)
- FAAV: [MIT News, 9 July 2026](https://news.mit.edu/2026/new-flapping-robot-swims-and-flies-like-diving-bird-0709); [EPFL news, 10 July 2026](https://actu.epfl.ch/news/a-flapping-robot-swims-and-flies-like-a-diving-b-2/); [DSpace@MIT record with abstract](https://dspace.mit.edu/handle/1721.1/169536); 250 g figure from [ZME Science 2026](https://www.zmescience.com/science/news-science/this-250-gram-robot-can-swim-underwater-then-fly-into-the-sky-using-its-flapping-wings-like-a-diving-bird/) [snippet]
- Tri-RoboInsect: [Wang et al. 2026, Microsystems & Nanoengineering (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC13590654/)
- RoboFly: [Chukewad et al. 2020, arXiv 2001.02320](https://arxiv.org/abs/2001.02320)
- SUSTech vehicle: [He et al. 2024, Biomimetics (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11505417/)
- ZS-Puffin: [arXiv 2508.08690v1, 2025](https://arxiv.org/html/2508.08690v1)

#### Frequency ratio and the reasoning given

- RoboBee: a scaling relation predicted 5 Hz in water for a robot that flapped at 140 Hz in air (28:1), but at 5 Hz the robot pitched 14.8 deg and was unstable; simulation and experiment agree it is unstable below 9 Hz, stable at 11 Hz (9.4 deg pitch). For the previous design the lowest stable swimming frequency was almost twice the in-water resonance, which shortened actuator life; the redesigned 175 mg robot has an in-water resonance of about 9 Hz and is upright-stable when driven at that resonance. [Chen et al. 2017](https://smrl.mit.edu/wp-content/uploads/2019/10/science_robotics_fly_swim_robobee.pdf) — HW + SIM
- RoboBee: because stable swimming needs 9-13 Hz, the authors raised the *aerial* frequency to 220-300 Hz and cut wing area by 40% so the same actuators and wings serve both fluids. The design was driven backwards from the water requirement. [Chen et al. 2017](https://smrl.mit.edu/wp-content/uploads/2019/10/science_robotics_fly_swim_robobee.pdf) — HW
- RoboBee: actuators failed above 15 Hz in water (earlier design), so the usable water band is narrow. [Chen et al. 2017](https://smrl.mit.edu/wp-content/uploads/2019/10/science_robotics_fly_swim_robobee.pdf) — HW
- FAAV: the press reports about 5 Hz for the 1 m/s swim and "a similar frequency" for 6 m/s flight; wings must be flexible enough to reduce flapping amplitude in water yet stiff enough to hold the robot up in air; medium (80 cm) wings were the most reliable across flying, swimming and transition. [MIT News 2026](https://news.mit.edu/2026/new-flapping-robot-swims-and-flies-like-diving-bird-0709); [EPFL 2026](https://actu.epfl.ch/news/a-flapping-robot-swims-and-flies-like-a-diving-b-2/) — HW, [press]
- FAAV abstract: adjusting flapping frequency, flexible wings and strong actuation give smooth transitions "without folding wings or legs"; larger wings help flight without much loss of underwater efficiency; tail-to-body distance and exit angle shape the exit. Note the abstract says frequency *is* adjusted, while the press gives a single ~5 Hz figure: the exact air and water frequencies are not confirmed. [DSpace@MIT 2026](https://dspace.mit.edu/handle/1721.1/169536) — HW, abstract only
- FAAV's bird reference, per MIT: small diving birds flap about 10 times per second in air and about 4 in water. [MIT News 2026](https://news.mit.edu/2026/new-flapping-robot-swims-and-flies-like-diving-bird-0709) — [press]
- Alcids (four species, 450 g to 1 kg): about 7-11 Hz in air and 2-4 Hz in water; common murres swam at 2.4 Hz. [Lapsansky, Zatz & Tobalske 2020, eLife](https://pmc.ncbi.nlm.nih.gov/articles/PMC7332295/) — biological measurement
- The SUSTech and ZS-Puffin vehicles flap only in water (0.4 Hz at 4.82 kg; ~2.4 Hz at 1.61 kg) and fly on propellers, so they give no air:water ratio. [He et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11505417/); [ZS-Puffin 2025](https://arxiv.org/html/2508.08690v1) — HW

#### Conflicts and cautions on FAAV (the most relevant precedent)
- Venue is *Science* (393:207-211), not Science Robotics. One search summary attached RoboBee's abstract (hovering, landing) to FAAV; that is wrong and is not used here. [DSpace@MIT 2026](https://dspace.mit.edu/handle/1721.1/169536)
- Mass: "under 300 g" in both institutional releases, "250 g" only in secondary coverage. [MIT News 2026](https://news.mit.edu/2026/new-flapping-robot-swims-and-flies-like-diving-bird-0709); [ZME Science 2026](https://www.zmescience.com/science/news-science/this-250-gram-robot-can-swim-underwater-then-fly-into-the-sky-using-its-flapping-wings-like-a-diving-bird/)
- The 60/80/100 cm figures are described as wings "wide"; whether that is full span is not confirmed. [MIT News 2026](https://news.mit.edu/2026/new-flapping-robot-swims-and-flies-like-diving-bird-0709)
- The 70 deg is a body pitch that keeps the wingtips off the surface per MIT and EPFL; steeper and it tips back in. A search summary of secondary coverage (outlet not identified) described it as a tail angle instead. [MIT News 2026](https://news.mit.edu/2026/new-flapping-robot-swims-and-flies-like-diving-bird-0709)
- The reported exit tests start with the robot about 0.5 m below the surface. The abstract says the robot can "plunge into water", but the press read here describes no air-to-water entry test and no single-run fly-dive-swim-exit-fly cycle. [MIT News 2026](https://news.mit.edu/2026/new-flapping-robot-swims-and-flies-like-diving-bird-0709); [DSpace@MIT 2026](https://dspace.mit.edu/handle/1721.1/169536)
- A range estimate of about 6 km flying or 2 km swimming per charge appears only in a search summary of secondary coverage; the outlet was not identified and the page was not opened, so there is no usable source link for it. Treat as unverified.

### Inferences
- Air:water frequency ratio by machine: RoboBee about 20-30:1 (220-300 Hz over 9-13 Hz), alcids about 2-3:1, FAAV near 1:1 if the press figure holds (unresolved against the abstract, which says frequency is adjusted). The ratio shrinks with size. At FAAV scale wing compliance (cutting amplitude in water) is reported as part of the fix for the density step; how much is done by frequency and how much by compliance is not known from what was read.
- For a single-motor crank flapper, FAAV is evidence that one flapping DOF plus one tail DOF is enough for swim, exit and forward flight at ~0.25-0.3 kg. That is the least actuated same-wing air-water machine found.
- RoboBee's lesson that transfers across scale: the water frequency has a floor set by body pitch stability (9 Hz in their case), so size the water mode first and let the air mode follow.

### Gaps
- FAAV full paper text was not read. An open-access copy exists at [DSpace@MIT](https://dspace.mit.edu/handle/1721.1/169536) (bitstream `/bitstreams/f687c5d6-35b2-4622-9ffc-c08a9d7af221/download`); the download returned HTTP 429 during this search and only the abstract was read. This is the single most valuable follow-up. Exact mass, span, air and water frequencies, wing stiffness, buoyancy, motor power and whether air-to-water entry was shown on hardware are unconfirmed.
- No flapping-wing aerial-aquatic hardware from Beihang, NUAA or SJTU was found. The only Beihang item surfaced is a 2013 folding-wing, propeller-exit vehicle and the only SJTU item a 2022 delta fixed-wing vehicle, both cited inside [He et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11505417/); neither is a flapper and neither was opened.
- Izraelevitz & Triantafyllou (ICRA 2015, dual aerial/aquatic flapping propulsor) and Gu et al. (RA-L 2024, bistable morphing airfoil wings) are named in the [ZS-Puffin related work](https://arxiv.org/html/2508.08690v1) but were not opened; no specs.
- RoboBee wingspan and RoboFly full span were not extracted.
- Festo flapping machines (SmartBird, AquaPenguin etc.) and TU Delft DelFly were not searched; no multi-medium claim is made for them here.

---

## Q2. How did they exit the water, and what is the simplest proven exit method?

### Takeaway
Four exit methods are demonstrated on hardware: flapping-only breach at steep pitch (FAAV, ~250-300 g), electrolysis buoyancy rise plus oxyhydrogen detonation (RoboBee, 175 mg), propeller/rotor pull-out (SUSTech 4.82 kg at 75 deg pitch; ZS-Puffin 1.61 kg and TriphiBot 1.1 kg, pitch not stated), and stored-gas water jet (Imperial AquaMAV, ~200 g, fixed-wing). For a flapper above roughly 100 g the simplest proven one is FAAV's: swim up, pitch to about 70 deg, keep flapping; it adds no exit hardware at all.

### Cited Findings
- **Flapping-only exit (FLAP, HW, [press])**: FAAV swims up from ~0.5 m and leaves the water with wings alone when body pitch is about 70 deg, so the wingtips do not strike the surface; steeper pitch makes it fall back. No feet, no paddling. The team states nobody had previously flown out of water on wings. [MIT News 2026](https://news.mit.edu/2026/new-flapping-robot-swims-and-flies-like-diving-bird-0709); [EPFL 2026](https://actu.epfl.ch/news/a-flapping-robot-swims-and-flies-like-a-diving-b-2/)
- **Why flapping-only fails at insect scale (FLAP, HW, [paper])**: on RoboBee the measured surface-tension force on the four balance beams and chamber totals 18.8 mN in tap water (6.6 mN in soapy water) against a previously reported maximum lift of 3.1 mN, so direct lift-off is infeasible. [Chen et al. 2017](https://smrl.mit.edu/wp-content/uploads/2019/10/science_robotics_fly_swim_robobee.pdf)
- **Same wall on RoboFly (FLAP, HW, [paper])**: breaking the meniscus needs lift of about 800 mg-force, roughly 10x the robot's weight; the robot could not take off from water by flapping. The authors list explosive ejection, electrowetting of the legs and wave generation as candidate fixes (PROP). [Chukewad et al. 2020](https://arxiv.org/abs/2001.02320)
- **Buoyancy rise + combustion (FLAP, HW, [paper])**: RoboBee's sequence is (1) swim to the surface at 9-13 Hz; (2) electrolytic plates make oxyhydrogen, collected in a 33 mg chamber; (3) added buoyancy lifts the wings clear of the water while four outriggers on balance beams hold it upright by surface tension; (4) a sparker (about 0.2 mJ ignition energy, 300 V) detonates the gas. Take-off 2.5 m/s, 37 cm; with micro-openings in the chamber peak pressure drops 3.4x, take-off is 1.8 m/s and the robot is undamaged; a sealed reinforced chamber gave 3.4 m/s with large body rotation. The whole impulsive device is 40 mg. [Chen et al. 2017](https://smrl.mit.edu/wp-content/uploads/2019/10/science_robotics_fly_swim_robobee.pdf)
- RoboBee carries 30-45 mg of water residue after exit; the authors estimate a future vehicle needs 30 mg more payload and +/-0.1 mNm of pitch/roll torque to fly away afterwards. [Chen et al. 2017](https://smrl.mit.edu/wp-content/uploads/2019/10/science_robotics_fly_swim_robobee.pdf) — PROP
- RoboBee needs de-ionised water to avoid shorting its exposed actuators, per the RoboFly authors. [Chukewad et al. 2020](https://arxiv.org/abs/2001.02320)
- **Propeller pull-out (BORROW, HW, [paper])**: the SUSTech vehicle dives to ~5 m, pitches to 75 deg and exits on two propellers with thrust-to-weight near 2, climbing to 10 m. [He et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11505417/)
- **Rotor belly-sitter exit (BORROW, HW, [paper])**: ZS-Puffin exits from a floating position in about 3 s using thrust-vectored rotors, no tail supports. [ZS-Puffin 2025](https://arxiv.org/html/2508.08690v1)
- **Quadrotor exit (BORROW, HW, [paper])**: TriphiBot floats at 1000 RPM, switches to attitude control, detaches at ~1.2 s and tracks a trajectory from ~1.5 s; it needs a stable floating start and is sensitive to waves. [TriphiBot, arXiv 2602.01385, 2026](https://arxiv.org/html/2602.01385v1)
- **Stored-gas water jet (BORROW, HW, [snippet])**: Imperial's AquaMAV is a ~200 g fixed-wing aircraft with a reconfigurable wing that plunge-dives from flight and launches from below the surface, reaching over 11 m/s in under 1 s; press coverage names stored CO2 as the launch gas. [Imperial Aerial Robotics Lab, AquaMAV page (undated)](https://imperial.ac.uk/aerial-robotics/research/aquamav); [Imperial news (year not checked)](https://www.imperial.ac.uk/news/176306/new-drone-dives-like-bird-leaps/)
- **Electrowetting (FLAP, HW for entry only, [paper])**: Tri-RoboInsect uses Parylene-C-coated kirigami footpads and 225-300 V to collapse the meniscus and sink on command; surface tension supplies over 70% of its support on water. It does not exit. [Wang et al. 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13590654/)
- Water **entry** methods demonstrated: free fall from 2-10 cm with surfactant coating (RoboBee; Bond number 0.7 without soap blocks entry, 2 with soap allows it) [Chen et al. 2017](https://smrl.mit.edu/wp-content/uploads/2019/10/science_robotics_fly_swim_robobee.pdf); deep-stall landing with tail 20 deg up (SUSTech) [He et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11505417/); plunge dive with wing reconfiguration (AquaMAV, [snippet]) [Imperial](https://imperial.ac.uk/aerial-robotics/research/aquamav)

### Inferences
- Ranked by added parts for a flapper: (1) flapping-only at ~70 deg pitch, zero added parts, proven only at FAAV's scale and only from press; (2) propeller assist, one or two extra motors, proven at 1-5 kg; (3) stored-gas jet, one-shot per charge, proven on a fixed-wing; (4) electrolysis + combustion, proven only at 175 mg and without flight afterwards.
- RoboBee 2017 argued direct flapping exit was infeasible at its scale; FAAV 2026 shows it is feasible at ~1500x the mass. The obstacle is surface tension relative to weight, not flapping as such.
- The 70 deg figure is a geometric clearance condition (wingtips must clear the surface through the stroke) with an upper bound (tips back). In simulation the exit can be checked the same way: tip clearance over a stroke at the exit pitch.
- FAAV's exit success in the press depends on wing size, flap frequency and tail angle in combination; it is a tuned operating point, not a broad envelope. Robustness to waves is untested.

### Gaps
- FAAV exit speed, thrust-to-weight in water, buoyancy state (positive, neutral or negative) and success rate were not available from press or abstract.
- No source was found here for a flapper exiting by buoyancy rise alone without an impulsive stage.
- AquaMAV numbers are from search snippets; the calcium-carbide/acetylene combustion jet work from the same group was searched for and not found in results, so nothing is claimed about it.
- No direct cross-scale comparison of exit methods was found; the Kovac-group book [Between Sea and Sky (Zufferey, Siddall, Armanini, Kovac; Springer 2022)](https://www.springer.com/gp/book/9783030895747) is the likely place and was not opened.

---

## Q3. Which flapping-wing robots also move on the ground, and what is the simplest way?

### Takeaway
The simplest demonstrated ground locomotion for a flapper reuses the flapping drive with no added actuator: passive asymmetric elastic legs that rectify flapping vibration (T3, 37.4 g, 5.4 cm/s) or asymmetric stroke speed pushing on air drag (RoboFly, 74 mg). It is slow. Faster options add hardware: separate leg motors (JT-fly, 0.3 m/s) or wing-assisted legged running (BOLT, 2-2.5 m/s, snippet-grade; how its legs are driven was not verified). Passive wheels are proven only on rotor machines.

### Cited Findings

#### Catalogue B — flapping-wing machines with ground locomotion

| Machine (year, venue) | Mass | Span | Flap freq. | Ground method | Ground speed | Flight | Limits | Class, grade |
|---|---|---|---|---|---|---|---|---|
| **T3** tailless triple-flapping-wing robot (Xu et al., arXiv 2503.00805; accepted June 2025) | 37.4 g | 140 mm per wing, three wing modules | up to 25.1 Hz per module, 130 deg stroke | No extra actuator: curved, asymmetric elastic passive legs turn flapping vibration into forward motion; differential flap frequency steers | 5.4 cm/s max; 28 min at 5 cm/s | VTOL, hover ~6.5 min on 380 mAh 1S, 5.5 m/s max, lift 54.2 g (L/W 1.45); self-rights in 0.5 s | Forward-only crawl; no active yaw; hover attitude RMSE 4.8-7.1 deg | FLAP, [paper] |
| **JT-fly** (Wu, Xiao, Zhao, Mou, Cui, Liu, SJTU; IEEE RA-L 9:4734-4741, 2024) | ~35 g | 33 cm (figure questioned in a reader comment) | not stated | Six legs on two dedicated leg motors, separate from the two wing motors and two wing servos | 0.3 m/s; ~60 min crawling | ~8 min, up to 5 m/s; horizontal take-off; self-righting | Flight and crawl are fully separate systems (6 actuators); little payload | FLAP, [press: IEEE Spectrum] |
| **UW RoboFly** (2020) | 74 mg | 13 mm wing | ground 60 Hz (lift-off ~140 Hz) | No extra actuator: second-harmonic drive makes one half-stroke faster; net wing drag pushes the body on passive legs; steering by differential amplitude; swapping wings for equal-inertia rods stopped the motion (so it is aerodynamic, not inertial) | rises with frequency and amplitude; numeric value is in a figure, not extracted | controlled hover and landing, tethered | Tethered | FLAP, [paper] |
| **Tri-RoboInsect** (2026) | 140 mg | 35 mm body | crawl best at 8 Hz | SMA-driven frame/footpad deformation (which actuator drives the crawl is not fully clear from the text read) | 15.3 mm/s (0.46 BL/s) on smooth paper; the paper also gives 0.081 BL/s elsewhere (internally inconsistent); ~0.1 mm/s on glass; near stall on EPP foam | open-loop take-off only | Tethered; strongly surface-dependent | FLAP, [paper] |
| **BOLT** bipedal ornithopter (Peterson & Fearing, UC Berkeley; IROS 2011; thesis 2013) | 13 g | not found | not found | Two legs, 180 deg out of phase, with flapping wings assisting the run | 2.5 m/s with ground contact (lab page); "over 2 m/s" and take-off within ~1 m (thesis) | flies | — | FLAP, [snippet] |
| **DASH+Wings** (Peterson et al., UC Berkeley; 2011) | ~25 g | ~10 cm long | not found | Six legs plus two flapping wings; wings assist running | 1.29 m/s with wings vs 0.68 m/s legs alone | **Does not fly**: wing-assisted running and controlled aerial descent only | Not a flyer | FLAP, [snippet] |
| **RoboFalcon2.0** (Science Advances, year not confirmed) | not found | not found | not found | Two deployed support legs hold it at 45 deg elevation for a bird-style self take-off using flap-sweep-fold wing motion | stands, does not walk (per snippet) | bird-style take-off | — | FLAP, [snippet] |

Sources: [T3, arXiv 2503.00805v2, 2025](https://arxiv.org/html/2503.00805v2); [JT-fly, IEEE Spectrum 2024](https://spectrum.ieee.org/flying-robot-bug) and [dblp record](https://dblp.uni-trier.de/rec/journals/ral/WuXZMCL24.html); [RoboFly, arXiv 2001.02320, 2020](https://arxiv.org/abs/2001.02320); [Tri-RoboInsect 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13590654/); [Berkeley Biomimetic Millisystems ornithopter page (undated)](https://people.eecs.berkeley.edu/~ronf/Ornithopter/index.html), [Peterson & Fearing IROS 2011](https://people.eecs.berkeley.edu/~ronf/PAPERS/kpeterson-iros11.pdf), [Peterson thesis EECS-2013-195](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2013/EECS-2013-195.html); [RoboFalcon2.0, Science Advances](https://www.science.org/doi/10.1126/sciadv.adx0465) (page returned 403; snippet only)

#### Non-flapping ground ideas (BORROW)
- **DALER** (EPFL): deployable wings double as whegs for rough terrain; the stated design principle is to reuse one structure across modes to minimise mass. [Daler et al., EPFL Infoscience (year not confirmed)](https://infoscience.epfl.ch/record/187750/files/A%20Flying%20Robot%20with%20Adaptive%20Morphology%20for%20Multi-Modal%20Locomotion.pdf?version=1) — BORROW, [snippet]
- **RAVEN** (EPFL, Nature 2024): fixed wing + propeller with bird-like legs that walk, hop and jump into flight; the jump take-off was reported as more energy-efficient than taking off without it. [New Atlas 2024](https://newatlas.com/robotics/raven-flying-walking-robot/) — BORROW, [snippet]
- **TriphiBot** (2026): two passive wheels on a quadrotor, thrust aligned with ground motion by an off-centre centre of gravity; rolls at up to 3 m/s, crosses a 9 cm obstacle by pitching. Its "95.37% energy saving vs flight" is quoted from earlier work (TrofyBot), not measured in this paper. Ground clearance falls from 11 cm to 2 cm in ground mode. [TriphiBot 2026](https://arxiv.org/html/2602.01385v1) — BORROW, [paper]
- TriphiBot's own trade-off statement: active wheels cost flight efficiency through drive weight; passive wheels are less efficient on the ground because only the horizontal thrust component drives them. [TriphiBot 2026](https://arxiv.org/html/2602.01385v1)
- Other flapping/crawling machines named in T3's related work without specs: Tu et al. 2021 ("crawl and fly" with unified actuation), Li et al. 2023 (aerial-wall insect robot, wheels), Xu et al. 2024 (locust-inspired crawl-jump-glide), Shin et al. 2018 (gliding-walking). [T3 2025](https://arxiv.org/html/2503.00805v2)

### Inferences
- Complexity ladder for a flapper on land: (0 added actuators) vibration-rectifying passive legs or asymmetric-stroke drag, centimetres per second; (leg drive not verified here) wing-assisted legged running as in BOLT, metres per second; (2+ added actuators) independent legs as in JT-fly.
- No flapper found here uses passive wheels driven by wing thrust. On rotor machines the thrust vector can be tilted steadily; a flapper's thrust is along the body axis and periodic, so the transfer is unproven, not impossible.
- RoboFly's rod-swap control (same inertia, no aerodynamic area, no motion) is a clean null for wing-driven crawling and is cheap to reproduce in simulation.
- T3's and RoboFly's ground modes are not evidence of locomotion on wet, sloped or soft ground: T3 and Tri-RoboInsect both report strong surface dependence or forward-only motion.

### Gaps
- MALV (Case Western/NPS), Stanford SNAG, Caltech LEONARDO and M4, and perching ornithopters were not searched or not surfaced; no claim is made about them. (LEONARDO and M4 are rotor/ducted-fan machines, so they would be BORROW entries at most.)
- BOLT, DASH+Wings, RoboFalcon2.0, RAVEN and DALER figures are snippet-grade.
- No flapping robot was found that crawls on its wings in the way bats or alcids do on land.
- JT-fly primary paper not read; its numbers are from IEEE Spectrum.

---

## Q4. Has any single machine done all three media with flapping wings? What is closest, and what can be borrowed from rotor triphibians?

### Takeaway
No machine found in this search has flown, swum and moved on land on flapping wings. The closest are Tri-RoboInsect (140 mg, tethered: take-off, crawl, surface glide, controlled sinking, but no propelled swimming and no water exit) and RoboFly (74 mg, tethered: flight, ground, water surface only). The only full fly-swim-exit flapper, FAAV, has no ground mode. Rotor triphibians do exist (TriphiBot, 1.1 kg) and get land for free from two passive wheels.

### Cited Findings
- Tri-RoboInsect's authors describe their demonstrations as separate functional modes, open-loop, not a continuous mission; water exit is not shown; landing on disturbed water is listed as unsolved; lift from electromagnetic actuators is below piezo and DEA actuators in payload. [Wang et al. 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13590654/) — FLAP, HW, [paper]
- RoboFly covers air, ground and the air-water interface with two actuators and no mode-specific actuator, but stays on the surface and cannot leave it. [Chukewad et al. 2020](https://arxiv.org/abs/2001.02320) — FLAP, HW, [paper]
- FAAV: fly, swim, exit; ground locomotion not reported. [MIT News 2026](https://news.mit.edu/2026/new-flapping-robot-swims-and-flies-like-diving-bird-0709) — FLAP, HW, [press]
- RoboBee hybrid landed on the ground after its water exit only as a ballistic, passive landing. [Chen et al. 2017](https://smrl.mit.edu/wp-content/uploads/2019/10/science_robotics_fly_swim_robobee.pdf) — FLAP, HW, [paper]
- **TriphiBot** (BORROW, HW, [paper]): 1.1 kg, 35 x 34 x 34 cm quadrotor, two passive side wheels, negatively buoyant, 4S 3300 mAh. Flies (2 m/s), rolls (3 m/s), moves underwater and along a tank floor, takes off from the water surface. One propulsion set for all media via field-oriented-control motor drivers that hold low RPM in water (0-1200 RPM; 0.825 N/W vs 0.059 N/W for a conventional ESC). Electronics waterproofed with silicone sealant and UV glue. Underwater control is attitude-only; the tank is 3 x 2 x 0.6 m. [TriphiBot 2026](https://arxiv.org/html/2602.01385v1)
- An earlier triphibian with land, water-surface and aerial modes is described in [arXiv 2211.17022, 2022](https://arxiv.org/pdf/2211.17022) — BORROW, [snippet]
- **Wukong-Omni** (2026) states that effective propulsion across air, water and land has not yet been realised and that three-domain robots remain at an early stage. [arXiv 2603.02602, 2026](https://arxiv.org/html/2603.02602v1) — BORROW, [snippet]
- **TJ-FlyingFish** (ICRA 2023): 1.63 kg aerial-aquatic quadrotor with tiltable propulsion units; slightly negatively buoyant so it sinks slowly after landing on water. [arXiv 2301.12344, 2023](https://arxiv.org/pdf/2301.12344); [Popular Science 2023](https://www.popsci.com/technology/amphibious-quadcopter-drone/) — BORROW, [snippet]
- Mass list of aerial-aquatic rotor/fixed-wing vehicles from ZS-Puffin's table: CONOPS fixed-wing 5.6 kg; SJTU delta-wing 3 kg; Loon Copter 2.7 kg; TJ-FlyingFish 1.63 kg; Nezha III 14.68 kg (variable-buoyancy system); Diving Hawk 8.9 kg (tilt-rotor + variable buoyancy); ZS-Puffin 1.61 kg. [ZS-Puffin 2025](https://arxiv.org/html/2508.08690v1) — BORROW, [paper]
- Other fixed-wing aerial-aquatic references named in He et al.: EagleRay (NC State, one motor and propeller for both media, 0.89 m/s underwater) and ETH Dipper (folding wings, 3 m/s underwater). [He et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11505417/) — BORROW, [paper citing others]

### Inferences
- Borrowable for a flapper, in order of how directly they transfer: (a) slight negative buoyancy so that landing on water becomes entry with no mechanism (TJ-FlyingFish, TriphiBot); (b) one propulsion set across media with the drive electronics, not the mechanics, handling the load change (TriphiBot's low-RPM control in water is the rotor analogue of FAAV's low-frequency or compliant-wing water mode); (c) passive rolling elements with an offset centre of gravity for land; (d) conformal coating instead of sealed hulls.
- Chaining the two proven halves gives the shortest unproven step to a flapping triphibian: FAAV's architecture (one flap motor, one tail servo, compliant hydrophobic wings) plus a zero-actuator ground mode (T3-style rectifying legs, or passive wheels/skids). The ground mode on a FAAV-class body and the land-to-air take-off are the unproven links; FAAV's take-off is only shown from water.
- Negative buoyancy (rotor triphibians) and wing-only exit (FAAV) may conflict: a sinker has to produce net upward force in water continuously. FAAV's buoyancy was not found, so this is an open design question, not a known result.

### Gaps
- "None found" is a statement about this search (about 30 queries and fetches), not a proof of absence.
- Loon Copter design details and any wheel/ground mechanism were not retrieved; only its mass appears.
- The 2022 triphibian (arXiv 2211.17022) and Wukong-Omni were not opened.
- The final 22k characters of the Tri-RoboInsect paper (likely methods) were not read.

---

## Q5. Biological references: kinematic change between air and water, wing loading, scaling

### Takeaway
The only quantified biological reference retrieved is alcids: Strouhal number stays in the efficient band in both media (about 0.13-0.29 in water, about 0.12-0.27 in air at estimated airspeed) while wingbeat frequency drops to roughly a third to a half, stroke amplitude rises in water, stroke velocity is about 2x higher in air, and the stroke plane tilts forward by about 13 deg in water.

### Cited Findings
All from [Lapsansky, Zatz & Tobalske 2020, eLife 9:e55774](https://pmc.ncbi.nlm.nih.gov/articles/PMC7332295/) unless marked.
- Species: common murre, pigeon guillemot, horned puffin, tufted puffin; body mass 450 g to 1 kg.
- Wingbeat frequency: about 7-11 Hz in air, about 2-4 Hz in water; common murres averaged 2.4 Hz swimming; stroke durations were often 2-3x longer in water.
- Stroke amplitude was greater in water in all four species (values only in a figure). An earlier rhinoceros auklet study found near-equal amplitude, 87 deg in water vs 88 deg in air (Kikuchi et al. 2015, cited there).
- Stroke velocity: downstroke and upstroke velocities were significantly higher in air for all four species, about 2x.
- Strouhal number, horizontal swimming: murre 0.18, horned puffin 0.13, pigeon guillemot 0.15, tufted puffin 0.15. Descending: 0.21-0.29. In air at estimated airspeed: 0.12-0.27. Efficient band cited as 0.2-0.4; strictly aerial cruising birds span 0.12-0.47.
- Speeds: murres swim at about 1.6 m/s; assumed flight airspeeds 13-25 m/s.
- Stroke-plane angle: 79 +/- 7 deg in air, 92 +/- 7 deg horizontal in water, 93 +/- 12 deg descending; the authors relate the forward tilt to countering buoyancy and drag.
- Horizontal swimming used quick, low-excursion upstrokes at near-horizontal chord angle.
- Muscles: two discrete stroke-velocity regimes imply either inefficient contraction velocity in one medium or a "two-geared" muscle with separate fibre sets; the latter is unconfirmed. Common murre flight is metabolically costly and its swimming cheap (Elliott et al. 2013, cited there).
- Wing loading: no numbers; alcid wing loading is high and nearly indistinguishable from foot-propelled diving birds that fly.
- Dippers (*Cinclus*) are named as the only dual-medium passerines and as a test case for the two-gear idea; no kinematic data.
- About 100 bird species both fly and swim; most paddle with their feet at the surface to take off, which FAAV did not need. [MIT News 2026](https://news.mit.edu/2026/new-flapping-robot-swims-and-flies-like-diving-bird-0709) — [press]
- FAAV's abstract says the transitions work without folding the wings. [DSpace@MIT 2026](https://dspace.mit.edu/handle/1721.1/169536)
- Insect-scale references used by robot builders: stoneflies and mayflies skim the water surface on flapping wings (RoboFly's model); the water-lily beetle (the paper's "nymphaeae") leaves the surface by building vertical oscillation until inertia breaks the film, with required lift-to-weight about 3.4 against about 10 computed for RoboFly. [Chukewad et al. 2020](https://arxiv.org/abs/2001.02320)

### Inferences
- Engineering rule from alcids: hold Strouhal number, not frequency. With St = f*A/U roughly equal in both media, speed falling from ~15 m/s to ~1.6 m/s (about 9x) and frequency falling about 3x, the tip excursion A must be roughly 3x smaller in water. The paper nevertheless reports larger angular amplitude in water, so the effective flapping radius must be shorter underwater; that points at the span-reduction question listed under Gaps and is my arithmetic, not a stated result. The water stroke is slow and tilted forward.
- Alcids are in the mass range (0.45-1 kg) adjacent to FAAV (~0.25-0.3 kg), and FAAV's co-author list includes Lapsansky, so the alcid data is the biological reference that the one working air-water flapper was actually built against.
- The alcid "two-gear" problem is a muscle problem. An electric motor with a wide speed range, or a compliant wing, sidesteps it; FAAV uses one motor for both media, at frequencies not confirmed here.

### Gaps
- Underwater span reduction (partly folded wing) is not addressed in the eLife text read; no number was found. Do not quote one.
- No kinematic or wing-loading data retrieved for diving beetles (Dytiscidae), flying fish, gannets or dippers. No robot found in this search cites Dytiscidae as its model.
- Reduced-frequency values were not found in any source read.
- The 5,967 trailing characters of the eLife page were not read.

---

## Q6. What scale makes the triphibian problem easiest, per the literature's own arguments?

### Takeaway
The measured evidence favours the small-bird scale (roughly 0.1-1 kg) for a flapper: at milligram scale surface tension is about 10-11x body weight and blocks both entry and exit, while at ~0.25-0.3 kg a flapper has left the water on wings alone. Above ~1.5 kg every built machine found switches to propellers for flight and exit. The sources state the milligram-scale obstacle explicitly; the "small bird is easiest" conclusion is my inference from the set of built machines.

### Cited Findings
- At millimetre scale surface tension is comparable to or larger than weight: RoboBee's Bond number is 0.7 in plain water (entry blocked) and 2 with surfactant; total surface force 18.8 mN in tap water vs 3.1 mN maximum lift. [Chen et al. 2017](https://smrl.mit.edu/wp-content/uploads/2019/10/science_robotics_fly_swim_robobee.pdf) — HW
- An impulsive mechanism under 50 mg was itself a design difficulty; an earlier device took off a 68 mg robot but not repeatably. [Chen et al. 2017](https://smrl.mit.edu/wp-content/uploads/2019/10/science_robotics_fly_swim_robobee.pdf)
- RoboFly: Bond number 0.31; needs about 9-10x its weight in lift to leave the water; surface tension is what holds it up on the surface. [Chukewad et al. 2020](https://arxiv.org/abs/2001.02320) — HW + analysis
- Chen et al. argue flapping-wing locomotion in both media places no constraint on vehicle size or weight, and that passive swimming stability generalises to larger robots; they also argue fixed wings suffer high frictional drag in water and rotorcraft must tilt 90 deg and present a large frontal area, and that air propellers and water propellers need different shapes. [Chen et al. 2017](https://smrl.mit.edu/wp-content/uploads/2019/10/science_robotics_fly_swim_robobee.pdf) — authors' argument
- Insect-scale machines are all tethered: RoboBee, RoboFly, Tri-RoboInsect. [Chen 2017](https://smrl.mit.edu/wp-content/uploads/2019/10/science_robotics_fly_swim_robobee.pdf); [Chukewad 2020](https://arxiv.org/abs/2001.02320); [Wang 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13590654/)
- At under 300 g FAAV is untethered and exits by flapping. [MIT News 2026](https://news.mit.edu/2026/new-flapping-robot-swims-and-flies-like-diving-bird-0709) — [press]
- At 30-40 g, T3 and JT-fly are untethered, fly 6.5-8 min and crawl 28-60 min, with no water capability. [T3 2025](https://arxiv.org/html/2503.00805v2); [IEEE Spectrum 2024](https://spectrum.ieee.org/flying-robot-bug)
- At 1.6-4.8 kg, ZS-Puffin and the SUSTech vehicle flap only underwater, at 0.4-2.4 Hz, limited by servo torque and speed (76 deg/s max on SUSTech), and fly on propellers. [ZS-Puffin 2025](https://arxiv.org/html/2508.08690v1); [He et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11505417/)
- Alcids, nature's same-wing air-water flappers, are 450 g to 1 kg in the study sample. [Lapsansky et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7332295/)

### Inferences
- RoboBee's weight is about 1.7 mN (175 mg), so 18.8 mN of surface force is about 11x weight; RoboFly's own figure is about 10x. At FAAV's mass the same wetted-perimeter forces are negligible against roughly 2.5-3 N of weight. Surface tension stops being a design driver somewhere between gram and hundred-gram scale; no source read pins the crossover.
- By scale, what is proven: ~100 mg: all three media touched, always tethered, no water exit without explosives. ~35 g: fly + crawl untethered. ~250-300 g: fly + swim + wing-only exit untethered. >1.5 kg: flapping survives only as the underwater propulsor.
- The least-risk scale for a flapping triphibian is therefore ~0.1-0.5 kg: it inherits FAAV's exit and air-water wing, sits inside the alcid mass range, and is close enough to the 35 g crawl-and-fly machines that their ground mechanisms are plausible to scale. The upper bound is set by flapping actuator power density (inference from the >1.5 kg machines all abandoning aerial flapping, not a stated result).

### Gaps
- No review was opened that states an optimal scale outright. Candidates not read: [Between Sea and Sky, Springer 2022](https://www.springer.com/gp/book/9783030895747); the insect-scale multimodal review in [Science China Technological Sciences 2022](https://link.springer.com/article/10.1007/s11431-022-2142-9); the UAUV review in [Applied Sciences 15(22):11868, 2025](https://www.mdpi.com/2076-3417/15/22/11868) (it classifies vehicles as rotary, fixed, folding, hybrid and flapping-wing).
- FAAV's own scale argument, if any, is in the paper and was not read.

---

## Q7. What design simplifications do the papers recommend?

### Takeaway
The recurring recommendation is to reuse one actuation set across media and let passive structure do the adaptation: passive wing pitch or wing compliance, passive stability from wing damping, a frequency change instead of a second propulsor, hydrophobic wings and vented cavities, and passive legs for the ground.

### Cited Findings
- **One actuation set for all media**: RoboBee uses the same two actuators and passive-pitch wings for air and water, changing only frequency. [Chen et al. 2017](https://smrl.mit.edu/wp-content/uploads/2019/10/science_robotics_fly_swim_robobee.pdf) — HW
- **Passive stability in water**: an aerial flapper that is unstable in air becomes passively upright-stable in water at the right frequency through wing damping; raising pitch inertia and lowering the centre of mass reduces body pitching. This allowed open-loop swimming with no underwater sensing. [Chen et al. 2017](https://smrl.mit.edu/wp-content/uploads/2019/10/science_robotics_fly_swim_robobee.pdf) — HW + SIM
- **Compliant wings instead of folding**: FAAV transitions without wing folding or legs; wing flexibility limits amplitude in water; wings and tail are swappable and medium wings were best. [DSpace@MIT 2026](https://dspace.mit.edu/handle/1721.1/169536); [MIT News 2026](https://news.mit.edu/2026/new-flapping-robot-swims-and-flies-like-diving-bird-0709) — HW
- **Single flapping motor + crank + one tail servo**: FAAV's entire actuation as described. [EPFL 2026](https://actu.epfl.ch/news/a-flapping-robot-swims-and-flies-like-a-diving-b-2/) — HW, [press]
- **Hydrophobic wing coating**: FAAV's membranes carry hydrophobic nanoparticles to shed water. [MIT News 2026](https://news.mit.edu/2026/new-flapping-robot-swims-and-flies-like-diving-bird-0709) — HW. RoboBee quantifies why: 30-45 mg of residual water on a 175 mg robot shifts the centre of mass. [Chen et al. 2017](https://smrl.mit.edu/wp-content/uploads/2019/10/science_robotics_fly_swim_robobee.pdf)
- **Micro-openings / venting**: holes (34 micrometre radius) in RoboBee's chamber let trapped air out for entry and vent the detonation, cutting peak pressure 3.4x and preventing damage; surface coating (surfactant) reduces surface tension for entry. [Chen et al. 2017](https://smrl.mit.edu/wp-content/uploads/2019/10/science_robotics_fly_swim_robobee.pdf) — HW
- **Buoyancy trim**: RoboBee uses four sealed outriggers (2.5 x 2.5 x 1 mm) for underwater stability and surface uprightness, and sinks passively when switched off. [Chen et al. 2017](https://smrl.mit.edu/wp-content/uploads/2019/10/science_robotics_fly_swim_robobee.pdf) — HW. Rotor triphibians choose slight negative buoyancy. [TriphiBot 2026](https://arxiv.org/html/2602.01385v1); [Popular Science 2023](https://www.popsci.com/technology/amphibious-quadcopter-drone/) — BORROW
- **Passive legs that rectify wing vibration**: T3 gets crawling, self-righting, multi-DOF flight and VTOL from three actuators. [T3 2025](https://arxiv.org/html/2503.00805v2) — HW
- **Asymmetric stroke speed for ground and surface thrust**: RoboFly adds a second harmonic (amplitude ratio -0.3 to 0.3) to the drive signal; no mechanism change. [Chukewad et al. 2020](https://arxiv.org/abs/2001.02320) — HW
- **Compliant landing gear**: RoboBee landed upright 60% of the time on pretensioned nylon cloth; the authors recommend compliant legs or passively self-orienting designs. [Chen et al. 2017](https://smrl.mit.edu/wp-content/uploads/2019/10/science_robotics_fly_swim_robobee.pdf) — HW + PROP
- **Reuse one structure across modes** to minimise mass (wings as whegs). [DALER, EPFL (year not confirmed)](https://infoscience.epfl.ch/record/187750/files/A%20Flying%20Robot%20with%20Adaptive%20Morphology%20for%20Multi-Modal%20Locomotion.pdf?version=1) — BORROW, [snippet]
- **Counter-examples (what added complexity cost)**: JT-fly's separate flight and crawl systems need six actuators and are flagged as an optimisation target. [IEEE Spectrum 2024](https://spectrum.ieee.org/flying-robot-bug). Servo-driven underwater flapping is torque- and speed-limited at kg scale. [He et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11505417/); [ZS-Puffin 2025](https://arxiv.org/html/2508.08690v1). SMA morphing is too slow for closed-loop flight. [Wang et al. 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13590654/)
- **Still open on the simplest machine**: FAAV cannot turn; the team is working on wings that also twist. [MIT News 2026](https://news.mit.edu/2026/new-flapping-robot-swims-and-flies-like-diving-bird-0709) — PROP

### Inferences
- The least complicated known-working set, part by part: flight + swim + water exit from one crank-driven flapping motor, compliant hydrophobic membrane wings and one tail servo (FAAV, proven at <300 g, press-grade evidence); ground from passive rectifying legs (T3, proven at 37 g, on a different body). Proven separately, never together.
- Unproven for that combination: air-to-water entry as a tested manoeuvre (not evidenced in what was read), turning in either fluid, any ground locomotion on a FAAV-class body, take-off from land, operation in waves or wind, and closed-loop control across transitions.
- Wing folding is not required for the air-water pair by FAAV's account. That removes a mechanism the earlier literature (AquaMAV, Beihang 2013, ETH Dipper, all fixed-wing) treated as necessary.
- Passive wing pitch by flexure is proven at insect scale (RoboBee) and passive wing compliance at bird scale (FAAV); neither source read gives a stiffness number that could be copied.

### Gaps
- No stiffness, hinge or membrane specification for a dual-medium wing was retrieved.
- No source read quantifies the mass or drag penalty of carrying ground-contact hardware through water and air.
- Waterproofing of a crank flapping transmission is described only as "a waterproof motor"; no detail.
