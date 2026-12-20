# PZ: does the outside solver reproduce a measured reciprocating wing? (pre-registration)

2026-12-03, committed before any case is built. The user chose this ahead of repairing the strip solver.

## Question and what hangs on it

PX's hover reading (outside solver / strip solver = 0.63) is the only evidence that the strip solver over-predicts the
machine's flapping lift by a third. The outside solver (OpenFOAM v2412, laminar, `px/`) was qualified only on revolving
wings (Q2 passed; Q1 failed with cause open); "stroke reversal, the flip and the wing meeting its own wake are
unvalidated" (`PREREG_PX_cfd.md`). PY (`PREREG_PY_reciprocating.md`) gives a measured reciprocating case with a full
kinematic reconstruction: Gehrke & Mulleners 2021, on which the strip solver read 1.01-1.21 of the measurement with
inflow on.

- If the outside solver matches the measurement, it is qualified on reciprocation at Re 4.9e3, and PX's 0.63 stands as
  evidence against the strip solver at the machine's stroke (the cause then lies in Reynolds number or in the machine's
  stroke, not in reciprocation as such).
- If the outside solver reads well below the measurement, PX's 0.63 is not evidence against the strip solver until
  the outside solver's deficit is understood.

## Cases and motion

G-hi, G-mid, G-eff exactly as PY ran them: R0 = 0.033 m, R = 0.107 m, c = 0.034 m, rigid flat plate (thickness as PX's
plates, scaled), sinusoidal stroke 180 deg peak to peak, the commanded alpha(t) of PY's base PCHIP closure under
amendment 3, pitch axis as PY used, Re 4,905 on the paper's definition. Dimensionless as `case.py build rev` does
(unit chord, rho = 1, nu = 1/Re on the paper's U = 2 Phi_pp f R2). Whole-mesh solid-body motion (stroke plus pitch),
no overset. Motion table from PY's rig, so both solvers see the same kinematics.

Mesh family, closure and time-step rule as PX's level 0 (laminar). Outer boundary at least 8 chords from the swept
volume; the tank walls are not modelled (the paper's minimum tip clearance is 6.91 c).

Measured CL as PY uses it (half-stroke mean of the digitised trace, and the stated stroke means 2.09 / 1.71 / 1.20);
the same lift direction and normalisation.

## Checks before reading

1. Motion: the mesh's wing points against the commanded pose at 12 samples over the run, to 1e-6 chord.
2. Periodicity: run 6 cycles; read cycles 5-6 if cycle 6's mean CL is within 5 % of cycle 5's; otherwise run to 8 and
   read 7-8 under the same rule; if that fails too, report as a start-up value, no band.
3. Time step: G-mid repeated at half the time step; its read CL within 3 % of the base.
4. Mesh: G-mid on the coarse plate family; recorded as support (not a refinement), as PX did.
5. Cost: if the measured rate puts a case over 12 h on this machine, it is not run and that is reported. At most two
   solver jobs at once (memory).

## Bands (frozen)

r_m = outside solver stroke-mean CL / measured stroke-mean CL, per case.

- **Qualified:** G-hi and G-mid both in [0.85, 1.15].
- **Under-predicts:** G-hi and G-mid both below 0.80.
- **Otherwise:** not decided.
- G-eff reported, not gated (low incidence; the paper's most efficient case).

## Prediction (mine, frozen)

Qualified: r_m for G-hi and G-mid in [0.85, 1.15]. Reason: at Re 4.9e3 a laminar solve with separation fixed at sharp
edges is the regime such solvers are usually validated in. If this fails, my belief that PX's 0.63 measures the strip
solver is what moves.

Also reported, not gated: the CL(t) traces against the measurement and against PY's strip traces on one figure per
case; the force in the end-of-stroke rotation (where PY found the strip above the measurement).

## Disclosed before freezing

PY's results and traces (all three cases, both solvers' strip readings) are known. No outside-solver number on these
cases exists.

## Result (2026-12-20)

**Qualified** (`post_pz.py read`: "qualified for reciprocating plate only"). The prediction held.

| case | cells | steps / cycle | cycle 6 vs 5 | CL (cycles 5-6) | measured | r_m | strip / measured (PY, inflow on) |
|---|---|---|---|---|---|---|---|
| G-hi | 353,808 | 1,680 | +0.02 % | 2.2438 | 2.09 | **1.074** | 1.006 |
| G-mid | 353,808 | 1,680 | +0.05 % | 1.9360 | 1.71 | **1.132** | 1.079 |
| G-mid, half dt | 353,808 | 3,360 | -0.10 % | 1.9320 | 1.71 | 1.130 | |
| G-mid, coarse plate | 67,656 | 1,680 | -0.24 % | 1.9368 | 1.71 | 1.133 | |
| G-eff (not gated) | 353,808 | 1,680 | -0.19 % | 1.4148 | 1.20 | 1.179 | 1.215 |

- Checks: motion at most 3.5e-12 chord; half dt -0.21 % (bar 3 %); coarse plate +0.04 % (1,584 s of wall time against
  31,962 s). All five cases exit 0 at 6 cycles.
- On this plate the two solvers agree with each other: outside / strip 1.067, 1.049, 0.970. PX's 0.63 in the machine's
  hover is therefore not a property of reciprocation as such; `PREREG_R4_lift.md` takes the qualified branch.
- Waveform, rms against the digitised CL(t) where alpha is published (t <= t_c): outside 0.353 / 0.515 / 0.847, strip
  0.327 / 0.280 / 0.375 (G-hi / G-mid / G-eff). After t_c the mean CL is 0.121 / 0.321 / 0.318 measured,
  0.509 / 0.544 / 0.492 outside, 1.489 / 1.242 / 1.284 strip: the strip's excess is in the end-of-stroke rotation.
- The outside solver's force has spikes a few steps long (instantaneous CL from -98 to +123). A 41-step median filter
  (81 at half dt) moves the read means by at most 0.5 % and leaves r_m at 1.069 (G-hi) and 1.135 (G-mid): the verdict
  does not depend on them. Their cause is not established. They are inside the outside solver's rms above.
- G-eff was resumed. Its 745 overlapping steps differ by at most 1.9e-6 of the peak force, under the 4e-6 of the
  restart check, but `checked_forces` asks for identity, so the superseded rows of the first segment were removed in
  the working copy before `post`. The checker is unchanged.
- The rows (`results/PZ_rows.jsonl`) are on the user's machine and not in this commit.
