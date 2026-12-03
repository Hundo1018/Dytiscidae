# PY: does the strip solver over-predict a measured reciprocating wing? (pre-registration)

2026-12-03, written and committed before the rig exists and before any strip-solver number on these cases.
The user chose this route (find measured data, repair from it, keep the outside solver as the test).

## Question and what hangs on it

PX: on the machine's hover stroke the outside solver (OpenFOAM) reads 0.63 of the strip solver's lift; on a steady
revolving wing at the same Reynolds number the two agree with each other and with the pigeon wing
(`PREREG_PX_cfd.md`, last section). Does the strip solver also over-predict **measured** reciprocating wings?

- If yes, the over-prediction is a property of the strip model under reciprocation, and a repair is fitted to these
  measurements (not to the outside solver) and then tested on a held-out measured case and on PX (r >= 0.88).
- If no, the PX gap is not shown by measurement at Re 5e3-1e4, and no repair is fitted from these data.

## Cases (`sections/RECIPROCATING_SOURCES.md`; files in `sections/reciprocating/raw/`)

**G, primary: Gehrke & Mulleners 2021** (arXiv 2007.15729). Water, rigid rectangular plate, c = 34 mm, span R = 107 mm,
sinusoidal stroke 180 deg peak to peak, f = 0.25 Hz, no deviation; pitch profiles from a 7-parameter family (their
Fig. 2, Table 2). Three cases, each with a published alpha(t) and CL(t) (their Figs. 4, 6, 8, bold line): G-hi
(stroke-mean CL 2.09), G-mid (1.71), G-eff (the most efficient; its CL is read from the paper, not assumed).
CL = L / (1/2 rho R c U^2), U = 2 phi f R2, 2 phi the peak-to-peak stroke in radians, R2 the radius of the second
moment of area including the root cut-out R0. Stroke-mean over the last four of eight cycles; symmetric half-strokes.
- R0 is not stated in the text read so far. Derived: tip-to-tip 0.47 m gives R0 + R = 0.235 m, R0 = 0.128 m; then
  R2 = 0.184 m, k = pi c / (2 phi R2) = 0.185 (stated 0.19) and Re = 2 phi f c R2 / nu = 4,913 (stated 4,895). Three
  stated numbers agree, so R0 = 0.128 m is used; if the paper's Fig. 1c states another value, that value is used and
  the change is noted.

**K, held out: Kwon & Chang 2025** (Sci Rep, Table S1). Rigid hummingbird wing, hummingbird motion, water, Re ~10,150,
f = 0.25 Hz, stroke plane horizontal: stroke-mean CL 1.6263, CD 1.2006, wake developed (first 3-4 cycles excluded).
CL = (Fx cos a' - Fy sin a') cos psi / (1/2 rho U_tip^2 S r2^2), U_tip = 2 phi R f. Kinematics: stroke, rotation and
deviation from Fig. 2b / Supplementary Fig. S1 (third-order Fourier fits, figure only); planform from Supplementary
Fig. S2 (span 200 mm, r2 = 0.61 with the root gap). **K is never used to set anything in a repair.** If its planform
or root gap cannot be read from the figures to within the brackets below, K is reported as not reconstructable,
not guessed.

## Reconstruction (figures only, so a bracket on every read curve)

- Curves are read from the rendered figures twice, independently (two digitisations); the bracket on each strip
  result is the spread between the two readings, and at least +-2 deg on alpha and +-3 % on the stroke amplitude.
- Reading checks against numbers stated in the text: G-mid alpha 51 deg at t/T 0 and 35 deg at about 0.06; G-hi
  slightly above 35 deg at start rising to about 50 deg; G-eff down to about 21 deg at mid-stroke; end-of-stroke
  rotation starts near t/T 0.33 (G-mid). A reading that misses a stated number by more than 2 deg is redone.
- The digitised curves are saved as csv beside their source note, with the figure and page they came from.

## The rig (strip solver unchanged; no edit to `dytiscidae/physics/fluid.py` in this stage)

A new script beside `w5_separated.py`, reusing its pattern: one wing of strips on a hinge, driven kinematically
(stroke, pitch about the stated pitch axis, deviation for K), in water at the case's Reynolds number, `FluidSolver.apply`
as the flapper rig drives it, the default law, unsteady state on.
- Two brackets, as in PX: the per-machine inflow on and off.
- Force read: the fluid force on the wing from the solver (lift, drag), in the case's own lift direction and
  normalisation. Added mass in water is not in that force (the solver puts it in the mass matrix); a periodic
  added-mass force averages to zero over a cycle, so the stroke means are not affected; traces near reversal are.
  Stated beside every trace.
- Run eight cycles, read the last four (G) or cycles 5-8 (K), as the papers do.
- Pitch axis: G from the paper (if not stated: the leading edge and the mid-chord as a bracket); K from its figure.

**Rig checks, before any case is read (each must pass or the case is not read):**
1. Revolve mode of the same rig (fixed incidence 40 deg, R = 0.33, c = 0.10, Re 54,000, air): Cv and Ch within 1 % of
   `w5_separated.revolve` (1.529, 1.295 today).
2. Still wing (all angles held): stroke-mean force 0 to 1e-9 of the moving case's.
3. The commanded angles of the rig reproduce the digitised curves to 0.1 deg at every sample.
4. The normalisation reprints the paper's own Re and k (G) or Re (K) from the rig's geometry and speed to 2 %.

## Predictions (frozen)

Ratio = strip stroke-mean CL / measured stroke-mean CL, each case, inflow on and off, with the reconstruction bracket.

- **P1.** G-hi and G-mid: ratio in **[1.25, 1.90]** under both inflow settings (the strip over-predicts by a quarter or
  more, as on the PX hover, where it is 1.59).
- **P2.** In G-hi and G-mid the strip's excess over the measured CL(t) sits after the leading-edge vortex stops
  growing (t/T 0.2-0.45 of the half-stroke); in the end-of-stroke rotation the strip is below the measurement.
- **P3.** K (held out): ratio in **[1.20, 1.90]**.
- G-eff: no prediction (low incidence, the attached branch of the law; reported).
- **Rival (no over-prediction):** ratio in [0.85, 1.15] for G-hi and G-mid.

## Outcome rules

- **Over-prediction shown:** P1 holds for G-hi and G-mid under both inflow settings, brackets included. Then the next
  stage (a new pre-registration) fits one repair of the LEV's persistence under reciprocation to the G traces only,
  and tests it on K (ratio within [0.85, 1.15]) and on PX (r >= 0.88 single wing, with r_pair reported). No repair
  is written in this stage.
- **No over-prediction:** both G ratios inside [0.85, 1.15] under both settings. The PX gap is not reproduced by
  measurement at Re 5e3-1e4; the next data asked for is at Re >= 2.5e4 (Benedict 2016, paywalled).
- **Otherwise:** not decided by these data; reported with every number.
- A bracket that straddles a band edge counts as not decided for that case.

## Disclosed before freezing

Read before this file: the papers' text and figures (`sections/RECIPROCATING_SOURCES.md`); the rough cross-check that
put Kwon's 1.626 at about 1.32 on a mean-dynamic-pressure basis against the PX strip 2.34 and outside solver 1.47
(different wing and stroke; it informed the direction of P1-P3). No strip-solver number on G or K exists yet.
The Reynolds numbers here (4.9e3, 1.0e4) are below the strip law's tables (held at 6e4); at 30-55 deg the separated
branch carries the force and has no Reynolds input, so the hold matters only for G-eff.
