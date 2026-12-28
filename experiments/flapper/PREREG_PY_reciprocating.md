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

## Result (2026-12-03): stopped before any case was read

**No case was run.** Three gates stop it:
- stop 1 (G): the published alpha(t) does not cover the half-stroke;
- stop 2 (G): rig check 4 fails under the frozen geometry;
- rig check 1 fails (-6.4 %). The pre-registration says each rig check must pass or the case is not read, and
  check 1 is a check of the rig itself, so it bars K as well as G.

No strip-solver number exists on G or K. Rows: `results/PY_rows.jsonl` (25 rows). Rig and digitiser: `py_rig.py`.
Wall time: digitising plus checks, 26 s. Medium: `medium.py` has no `WATER`; `FRESHWATER` was used (nu 1.004e-6).
Re is quoted at the paper's 1.00e-6.

### Stop 1: the published alpha(t) does not cover the half-stroke

Figs. 3b-d, 4a, 6a, 8a and 11 all clip the pitch/incidence axis (alpha at 55 deg, beta at about 25 deg). The paper
says this is deliberate: "The axes limits in figure 4a ... cut off the fast rotation at the end of the stroke"
(p. 12). The bold line leaves the axis at t/T = 0.427 / 0.428 (G-mid, readings A / B), 0.425 / 0.423 (G-hi) and
0.432 / 0.432 (G-eff). Between there and t/T = 0.5, alpha has to rise from 55 deg through 90 to 180 - alpha(0)
(130 / 143 / 128 deg), and no figure shows how. The paper gives no per-case parameters for the 7-parameter family
(Table 2 gives only the bounds; Fig. 2 is a schematic, and the interpolant is not stated). Nothing is tabulated in
pages 19-31 either. The rig's `run_case` refuses an alpha(t) that does not cover [0, 0.5]. Rig check 3 and the
stroke means cannot be formed, and neither can P2's end-of-stroke clause.

Size of the hidden window, from the digitised curves only (no solver): 14-15 % of the half-stroke. It holds
1.6-2.3 % of the stroke's integral of sin^2 (dynamic pressure) and 1.3-1.6 % (G-hi), 3.1-3.3 % (G-mid) and
4.4-4.5 % (G-eff) of the measured CL integral. That window is where the solver's rotational and added-mass terms are
largest, and added mass is not in the force read. How much the window moves the strip's stroke mean is therefore
unknown, and no fill of the window was tried.

### Stop 2: under the frozen R0 the rig fails check 4, because the stated numbers conflict

The frozen geometry (R0 = 0.128 m from "tip-to-tip 0.47 m", 2 phi = pi) reprints k = 0.185 (stated 0.19, -2.8 %).
It does not reprint Re from the rig's own speed. The rig's mean stroke speed at R2 = 0.184 m is
2 Phi_pp f R2 = 0.289 m/s, so Re = 9,833 at nu = 1.00e-6 against the stated 4,895 (+101 %). **Check 4 fails.** The
prereg's Re (4,913) used U = 2 phi f R2 = pi f R2 = 0.145 m/s, which is half this rig's actual mean speed. Normalised
on that U, the strip CL would carry a factor of about 4 against the measurement from geometry alone.

The prereg's one anchor for R0 does not hold. In the paper's own sentence, 0.47 m = 2 x 6.91c (0.4699 m) exactly,
so 0.47 m is twice the stated tip clearance, not the tip-to-tip span. The 0.75 m tank, the 6.91c clearance and R then
give R0 = 0.375 - 6.91c - R = 0.033 m from stated numbers alone. Four other stated or drawn numbers favour the same
geometry, with U = 2 pi f R2 (the paper's "2 phi" read as 360 deg in its formulae). This reading is inferred and not
frozen:
- the PIV plane "at R2 ... or 0.56R from the wing root": R0 = 0.033 gives 0.550 R, R0 = 0.128 gives 0.524 R;
- the "6.91c minimum tip clearance" in a 0.75 m tank: R0 = 0.033 gives 6.91c, R0 = 0.128 gives 4.12c;
- Fig. 1c's drawn R0/R of about 0.30 (no number is printed, so the prereg's own rule leaves R0 = 0.128);
- Fig. 10a's peak u_s/U of about 1.2 for G-hi at beta of about 40 deg. With a sinusoidal 180 deg stroke,
  max(R2 phi_dot)/U = pi/2 needs U = 2 pi f R2; U = pi f R2 would give about 2.4. This was read by eye, not
  digitised.

With R0 = 0.033, the rig reprints Re 4,905 (+0.2 %) and k = c / (2 R2) = 0.185. That k is -2.6 %, just outside
2 %, against a stated k given to two digits; it equals the frozen geometry's k, because k depends only on
2 phi R2. The row field is `k_if_2phi_is_2pi`. Read literally with 2 phi = pi, k comes out 0.370. Under this
geometry U is the true mean speed at R2. R0 = 0.032 (the Fig. 1c proportion) gives Re -0.8 % and k 0.187.
Choosing either amends the frozen text, and that choice is the user's.

### Rig checks

1. Revolve mode against `w5_separated.revolve(40)` (1.5290, 1.2950): **failed**. The rig gives 1.4317 / 1.2134
   (-6.4 % / -6.3 %). Cause, measured: with inflow off in both, the two agree to 0.0 % (1.6736 / 1.5050). With
   this rig's root-body centre of mass moved to 0.1 m from the axis (where w5's root body, the wing itself, has
   it), the rig gives 1.5290 / 1.2955 (0.00 % / +0.04 %). `FluidSolver.apply` passes `fluid.machine_flow`, body
   1's centre-of-mass velocity, to `InducedFlow.update` as the flow through the disc (read at fluid.py about line
   1853). In w5 that body is the revolving wing, so the inflow model sees a forward speed of 0.1 omega and returns
   less downwash. PX's "the steady law matches Q2" rests on 1.529 / 1.295. With a still root the same law gives
   1.432 / 1.213. This is a dependence; which value is right is not settled here. In this rig body 1 is a still
   arm on the axis, as a flapper's fuselage is in hover. Neither `w5_separated.py` nor `fluid.py` was changed.
2. Still wing (stroke and pitch held, 2 cycles in fresh water at the frozen geometry): mean and peak force
   exactly 0 N. The ratio to a moving case was not formed, because none was run.
3. Not run: no full alpha(t) exists to command (stop 1).
4. **Failed** under the frozen geometry (stop 2): Re +101 %, k -2.8 %.

### Digitisation (both readings done; held as data for the next stage)

`sections/reciprocating/gehrke2021_{G-hi,G-mid,G-eff}_{A,B}.csv`: the bold line of Figs. 6, 4, 8 (PDF pages 16,
13, 18), alpha (panel a) and CL (panel b).
- Reading A: the 600-dpi embedded image, a colour mask with a chroma gate (the grey reference lines carry no
  colour) and the column mean.
- Reading B: the 300-dpi page render, its own frame and tick calibration, a tighter mask and the column median.
- Calibration: the x ticks found reprint the snapshot times (0.076, 0.177/0.156, 0.277/0.223, 0.344, 0.424,
  0.462) to 0.0004.

Reading checks against the stated numbers, all within 2 deg:

| case | alpha(0) | other stated numbers |
|---|---|---|
| G-mid | 50.0 / 49.9 (stated 51) | 35.8 / 35.9 at t/T 0.06 (35); minimum 31.7 at t/T 0.27-0.28, rising after about 0.33 |
| G-hi | 37.2 (slightly above 35) | maximum 51.1 (about 50) |
| G-eff | | minimum 21.3 at t/T 0.24-0.25 (21) |

The half-stroke mean of each digitised CL(t) against the stated stroke mean:

| case | readings A / B | stated | difference |
|---|---|---|---|
| G-hi | 2.085 / 2.084 | 2.09 | -0.3 % |
| G-mid | 1.686 / 1.685 | 1.71 | -1.4 % |
| G-eff | 1.173 / 1.173 | 1.20 | -2.3 % |

G-eff's stated mean CL is 1.20 (Fig. 8 caption). The two readings differ by at most about 0.5 deg, with small
blips where dashed lines cross the bold line. They share one source figure and one calibration routine, so their
spread is not an independent error. The bracket for a later run is the prereg's floor (+-2 deg, +-3 %). The
independent checks are the snapshot times, the stated alpha values and the CL means.

### Predictions and outcome

| | verdict | why |
|---|---|---|
| P1 | not decided | no case was run (stops 1 and 2) |
| P2 | not decided | as P1 |
| P3 | not decided | K was not read: rig check 1 failed |
| Rival | not decided | as P1 |

**Outcome rule that applies: "Otherwise: not decided by these data."** No repair is indicated either way.

`figures/PY_traces.png` shows the digitised alpha(t) and CL(t) (both readings) for G-hi, G-mid and G-eff, with the
hidden window shaded. It carries no strip trace. It was opened and compared with the source figures (curve
shapes and peaks) and with the rows (the shaded window against `alpha_clip_tT`). The png is gitignored
(`*.png`) and needs `git add -f`.

### Measured, inferred, not checked

- **Measured:**
  - the digitised curves and their checks;
  - the clip times and the hidden window's shares;
  - rig checks 1, 2 and 4 with the numbers above;
  - the cause of check 1's 6 % (inflow on and off; root centre of mass moved).
- **Inferred:**
  - that the paper's U is the true mean speed at R2 and that R0 is about 0.033 m (0.47 m = 2 x 6.91c, plus four
    indirect numbers, stop 2);
  - that the hidden window matters beyond its 2 % of dynamic pressure (rotational and added-mass terms peak there).
- **Not checked:**
  - K's reconstructability. Fig. S2 states the root gap (75 mm), span (200 mm), area (0.009788 m^2) and r2 (0.61),
    so the planform looks traceable. The pitch axis is drawn only, and the kinematics are in Fig. S1c.
  - Whether Gehrke's published data or code (not searched; no download made) give the case parameters or the
    full beta(t).
  - Whether `w5_separated.revolve`'s other numbers (W5, PX) carry the same root-mass dependence.

### What the next stage needs from the user (amendments, not made here)

(a) Choose a geometry: R0 = 0.128 as frozen, which fails check 4, or 0.033 m (from the tank and the clearance).
(b) Choose a source for the end-of-stroke rotation: the authors' parameters or data, or a stated, pre-registered
closure with its own bracket.
(c) Choose the check-1 target: w5's value with a moving root, or this rig's arm at rest.

## Amendment (2026-12-03), written after the stop above and before any strip-solver number on G or K

Decided by the coordinator (the user's standing rule: act, record why). No prediction, band or outcome rule changes.

(a) **Geometry: R0 = 0.033 m.** The frozen 0.128 m came from my misreading 0.47 m as the tip-to-tip span; in the
paper's sentence 0.47 m = 2 x 6.91c, the clearance. With 0.033 m the stated tank, clearance, Re (4,905 against 4,895),
PIV plane (0.550 R against 0.56 R) and Fig. 1c's proportion agree, and U = 2 Phi_pp f R2 is the true mean speed at R2.
Check 4 is amended to: Re within 2 %, and k equal to the stated value at its stated precision (0.19, two digits:
0.185-0.195). This widens the k tolerance from 2 % to the precision the paper gives; it is stated as a change.

(b) **End-of-stroke rotation: a closure with its own bracket.** By the paper's stated symmetry (front and back strokes
identical, the wing vertical at reversal) alpha = 90 deg at t/T = 0.5. Between the clip time t_c (each case's
digitised exit at 55 deg) and 0.5 two closures are run, and every stroke mean is reported for both; the bracket of
each case is their union with the digitisation floor:
- C-lin: alpha linear in time from (t_c, 55 deg) to (0.5, 90 deg);
- C-c1: the cubic Hermite from (t_c, 55 deg) with the digitised slope at t_c to (0.5, 90 deg) with C-lin's slope
  there. (Two closures: one with the measured entry slope, one without.)
The next half-stroke mirrors it. P2's end-of-stroke clause is read only before t_c; the window is reported apart.

(c) **Check 1: passed as a check of the rig's code path.** The rig equals `w5_separated.revolve` exactly with inflow
off (1.6736 / 1.5050 both) and to 0.04 % with the root mass placed as w5 places it (1.5290 / 1.2955). The production
rig keeps a still root body (a fuselage in hover); w5's moving root feeds the wing's own speed to the inflow model,
which is a property of that rig, not of a hovering machine. The inflow on/off bracket stays as frozen.

## Result under the amendment (2026-12-03): stopped again at closure (b), no case run

**No strip-solver number exists on G or K.** Amendment (b) cannot be commanded as written. New rows carry `py_amend_*`
stage tags (`results/PY_rows.jsonl`, rows 26-33); the earlier rows and csvs are unchanged. Code: `py_rig.py`
(`amend_g`, `figure_amend`, `amend_k`). Wall time: under 1 min, no solver run.

### Why (b) cannot be run

1. **The closures break pitch continuity at reversal.** C-lin and C-c1 end at alpha = 90 deg at t/T = 0.5. The
   mirrored half-stroke then starts at the digitised alpha(0), 37.2 / 50.0 / 52.1 deg (G-hi / G-mid / G-eff). That
   is a pitch step of 52.8 / 40.0 / 37.9 deg in one timestep, and the rig would have to invent how to cross it.
   - A continuous pitch needs alpha(0.5-) = 180 - alpha(0): 142.8 / 130.0 / 127.9 deg.
   - The paper says the same: "advanced rotation", alpha 51 deg "at the start of the stroke", and Fig. 2 puts the
     pitch at t/T 0.5 at minus its value at 0.
   - The amendment's premise that the wing is vertical at reversal does not hold in the paper.
2. **The paper's own snapshots contradict the closures inside the hidden window.** The plate angle was read from
   PIV panels e-j of Figs. 4, 6, 8 (published figure data; the thick bar is isolated by erosion and fitted by its
   principal axis).
   - The method checks out. In panels e-i it agrees with the digitised curves to -0.16 to +0.77 deg, readings A and
     B, inside the +-2 deg floor.
   - The leading edge is unambiguous. The end taken as the leading edge sits 0.24-0.28 c from the pitch axis
     (located from panels e-h), and the other end 0.72-0.76 c.
   - At t/T 0.462 (panel j) the plate stands at 105.7 / 91.9 / 90.3 deg. C-lin gives 72.1 / 71.8 / 70.4 there, and
     C-c1 73.1 / 72.2 / 75.1. Both are 15-34 deg off.

`figures/PY_traces.png` was redrawn. It shows the digitised alpha and CL, both closures, the PIV snapshot angles, and
the endpoints 180 - alpha(0) and alpha(0); it has no strip traces. It was opened and checked against these rows.

### Checks

| check | result |
|---|---|
| 4, as amended (R0 = 0.033 m) | **passed** narrowly: Re 4,904.9 (+0.2 %), k = c/(2 R2) = 0.185105, inside 0.185-0.195 by 0.0001 |
| 3, on the closed curves | not run: the closed curves are discontinuous at reversal, and they miss the panel-j angles |
| 1 | passed under (c) |
| 2 | still wing 0 N (earlier row) |

### Constraints a re-amendment can use (none chosen or run here)

| case | t_c | slope at t_c (C-lin's) | alpha at t/T 0.424 | alpha at t/T 0.462 | alpha(0.5-) |
|---|---|---|---|---|---|
| G-hi | 0.4255 | 570 deg per T (470) | 53.3 | 105.7 | 142.8 |
| G-mid | 0.427 | 525 (480) | 51.4 | 91.9 | 130.0 |
| G-eff | 0.432 | 1,018 (515) | 43.3 | 90.3 | 127.9 |

At t/T 0.424 the panels agree with the digitised curve; at 0.462 they are data inside the window. Slopes are from
reading A.

### K (reconstruction only, no solver run, capped)

**Planform: readable.** Reading A (column scan of the thin blue outline in Fig. S2, scaled from the stated 75 mm
gap) and reading B (the same mask closed and filled, so not an independent reading):

| | reading A | reading B | stated | difference |
|---|---|---|---|---|
| span | 199.4 mm | | 200 mm | |
| area | 0.009675 m^2 | 0.009677 m^2 | 0.009788 m^2 | -1.1 % |
| r2 | 0.602 | 0.600 | 0.61 | -1.3 / -1.6 % |

Csv: `sections/reciprocating/kwon2025_planform_A.csv`.

**Pitch axis: not established.**
- Fig. S2 draws a rod only up to r/R 0.34. Extended straight, its line sits at 0.16-0.20 c over the inner half,
  0.09 c at r/R 0.76, and in front of the leading edge beyond about r/R 0.85.
- The text states no rotation axis.

**Kinematics: not digitised (capped).**
- Fig. S1c is one 1,332 px jpeg, so there is no second raster.
- The zero and sign of the "rotational angle" are defined in article Fig. 2a, which was not downloaded.
- By eye the stroke runs about +60 to -82 deg (142 deg peak to peak). With r2 R c_bar and nu 1.0e-6 that reprints
  Re of about 10,160 (stated about 10,150); inferred.

K therefore stays **not reconstructable** under the frozen K clause until the pitch axis and the alpha convention
are given.

### Predictions and outcome

| | verdict | why |
|---|---|---|
| P1 | not decided | no case was run |
| P2 | not decided | as P1 |
| P3 | not decided | as P1 |
| Rival | not decided | as P1 |

**Outcome rule that applies: "Otherwise: not decided by these data."**

### Measured, inferred, not checked

- **Measured:**
  - amended check 4;
  - the snapshot angles and their residuals against the digitised curves;
  - the continuity steps;
  - K's span, area and r2;
  - the rod line's chord fraction.
- **Inferred:**
  - that the rotation passes 90 deg before t/T 0.5 and ends at 180 - alpha(0), from the paper's text, Fig. 2 and
    panel j;
  - K's Re reprint, from a stroke amplitude read by eye.
- **Not checked:**
  - K's pitch axis and alpha convention (article Fig. 2a not downloaded);
  - K's kinematics as two readings;
  - whether the authors' data give the full beta(t).

## Amendment 2 (2026-12-03), after the stop above and before any strip-solver number on G or K

Amendment (b) was wrong: the incidence is measured from the stroke direction, so a continuous pitch needs
alpha(0.5) = 180 deg - alpha(0), not 90 deg; and the paper's own snapshot panels put the plate at 105.7 / 91.9 / 90.3
deg (G-hi / G-mid / G-eff) at t/T 0.462. (b) is replaced; (a) and (c) stand. No prediction, band or outcome rule changes.

(b') **The hidden window is closed through the measured points**, with nothing else assumed: the digitised exit at
(t_c, 55 deg) with its digitised slope (570 / 525 / 1,018 deg per T), the snapshot angle at t/T 0.462, and
(0.5, 180 deg - alpha(0)) with the slope the mirrored next half-stroke starts with (the digitised slope at t/T 0,
mirrored). Two interpolants as the bracket: a monotone piecewise-cubic Hermite (PCHIP) through the three points with
those end slopes, and a clamped cubic spline through the same points and slopes. The snapshot angle carries +-2 deg,
run as two more variants of the PCHIP closure (four closures per case). A closure that is not monotone in the window,
or that differs from a snapshot angle by more than 2 deg at the snapshot times it passes through, is not used. Check 3
applies to the closed curves.

**K: reported not reconstructable in this stage.** Its pitch axis is not stated and the drawn rod does not fix it,
and the rotation angle's zero and sign are defined in a figure not downloaded. K is not run; P3 is not decided. The
authors' kinematic data or a stated pitch axis would be needed.

## Result under amendment 2 (2026-12-03): stopped before the runs

**One strip number now exists, so disclose it first.** While building the rig, a timing probe ran G-mid for 2 cycles
(kept: cycle 2), inflow on, base PCHIP closure, with the defects in items 3 and 4 below. It read stroke-mean
CL 1.869 (1.09 times the stated 1.71). It is not a result; it is recorded as row `py_a2_probe`. Anything written after
this point is written after that number. No other strip run was made, and `amend2` (the full run set) was not
launched. New rows: stages `py_a2_*`. Code: `py_rig.py` (`closure2`, `kin_table`, `run_g`, `check3`, `amend2`,
`amend2_diag`).

### What stops it

1. **G-hi has no accepted closure.** All four (PCHIP, clamped spline, PCHIP with the snapshot at +-2 deg) are
   non-monotone, overshooting by 0.0008-0.0012 deg in the last 0.0003 T. That is 40 times below one pixel of the
   reading (0.04 deg). The cause is structural: G-hi's digitised start slope is +12.6 deg per T (fit over 0.006 T),
   so the mirrored end slope is negative, and any C1 curve rising to 142.8 deg then has to turn over. Under the rule
   G-hi is not run, and without G-hi, P1 and the rival cannot be decided whatever G-mid gives. Whether the
   monotonicity test gets a tolerance (for instance the reading's resolution) is the coordinator's call.
2. **The exit node (t_c, 55 deg) is not on the digitised curve; this was my error in the earlier report.** t_c is
   where the bold line's top edge meets the frame, while the centreline is still lower. The closed curve therefore
   steps at t_c, and two candidate nodes exist; I picked neither (`py_a2_exit`):

   | case | centreline at t_c | step at t_c | centreline slope from unclipped columns | centreline reaches 55 at |
   |---|---|---|---|---|
   | G-hi | 53.1 deg | 1.9 deg | 343 deg per T | t/T 0.430 |
   | G-mid | 52.8 deg | 2.2 deg | 462 deg per T | t/T 0.4316 |
   | G-eff | 50.5 deg | 4.5 deg | 1,035 deg per T | t/T 0.436 |

   G-hi's last samples sit on a flat 53.09 deg, where the dashed line at t/T 0.424 interrupts the mask. Panel i
   (t/T 0.424) agrees with the curve there (residuals at most 0.6 deg, earlier rows).
3. **The start is under the line's end cap, so alpha(0) and the start slope depend on how they are read.**
   - At the left frame the line spans about 2 deg vertically (G-mid: top edge 51.0, centre 50.0, bottom 49.0;
     stated 51).
   - The start slope depends on the fit window. For G-mid it is -155 / -206 / -292 / -322 deg per T over
     0.004 / 0.006 / 0.01 / 0.02 T, and G-eff behaves alike (`py_a2_start`). (That row's `line_width_T` field is the
     line's vertical width in degrees, not in T.)
   - Amendment 2 fixes no window, and both the 180 - alpha(0) node and the mirrored slope inherit the choice.
4. **The rig's commanded pitch rate was discontinuous; this is a rig defect and was found before any run.** At t = 0
   it commanded +58 deg per T where the curve falls at -206 (G-mid), because the curve is held flat before its first
   sample at 0.0012 T. At t_c it stepped from 205 (smoothed visible curve) to 526 (the closure's exit slope). The
   integrated rate misses the angle change by 1.8-4.8 deg (`py_a2_rate`). This must be fixed in the rig, by the
   start and exit estimators shared between angle and rate, before any run.

### Decisions needed, to freeze before any trace is seen

| item | decision |
|---|---|
| (i) | a monotonicity tolerance, or another rule, for G-hi |
| (ii) | the exit node: the last unclipped centreline sample, or the centreline's 55-deg crossing |
| (iii) | the slope-fit window at both ends, and how alpha(0) is read under the end cap (centre or stated 51) |
| (iv) | how the +-2 deg floor moves the nodes (all nodes, or the visible curve only) |
| (v) | the P2 metric |

For (v), proposed: P2 holds if more than half of the strip's positive excess over the measured CL(t) on
[0, t_c) lies in t/T 0.2-0.45, and the mean of (strip - measured) is negative from the rotation start to t_c.

### Checks, predictions, outcome

| item | state |
|---|---|
| check 3 | the visible samples are reproduced to 0.008 deg; the closure nodes are not met at the t_c junction (items 2 and 4); not passed |
| check 4 | passed (earlier row) |
| checks 1 and 2 | stand |
| P1 | not decided |
| P2 | not decided |
| P3 | not decided |
| Rival | not decided |

**Outcome rule: "Otherwise: not decided by these data."**

`figures/PY_traces.png` was not redrawn (no strip traces exist), so it still shows amendment 1's closures.

**Measured:** every number above. **Inferred:** that the end cap biases the start, from the edge geometry; the
paper's stated 51 matches the top edge, not the centre. **Not checked:** the amendment-2 closures were not drawn.

## Amendment 3 (2026-12-03), written after the stop above

**Disclosed:** one strip number was seen before this amendment: a timing probe (row `py_a2_probe`; G-mid, 2 cycles,
inflow on, the base closure with the off-curve exit node and the discontinuous pitch rate) read stroke-mean CL 1.869,
1.09 of the stated 1.71. It is not a result. The choices below are mechanical rules fixed without reference to it;
predictions P1-P3, the rival, the bands and the outcome rules are unchanged.

- **Exit node:** the centreline's 55 deg crossing (on the curve), not the frame edge.
- **alpha(0) and end slopes:** the digitised centreline, slopes by a least-squares line over the first and last 0.01 T
  of the unclipped curve. Bracket variants: windows 0.004 T and 0.02 T.
- **Monotonicity:** a closure is monotone if it never reverses by more than 0.04 deg (one pixel of the reading).
- **The +-2 deg floor:** the whole alpha(t), nodes included, shifted by +2 and -2 deg, run as two variants of the base
  closure.
- **Pitch rate:** the rig commands the interpolant's own derivative, so the pitch rate is continuous at t_c and at
  reversal; the rate integrated over each window must reprint the angle change to 0.05 deg (added to check 3).
- **P2 metric:** P2 holds if more than half of the strip's excess over the measured CL on [0, t_c) lies in t/T
  0.2-0.45, and the strip reads below the measurement on average from the start of the end-of-stroke rotation to t_c.
- The bracket of each case is the union over every accepted variant (closures, windows, floor shifts) and both inflow
  settings are reported separately as frozen.

## Result under amendment 3 (2026-12-03)

**Run to the end.** 33 variants (3 cases x 11) were built and all passed acceptance and check 3. That gave 66 strip
runs: 8 cycles each, the last 4 read, dt 0.5 ms, inflow on and off, in 928 s on 3 workers. Rows have stages
`py_a3_variant`, `py_a3_run`, `py_a3_bracket`, `py_a3_verdict`, `py_a3_P2_final`, `py_a3_diag_smooth`; traces are
in `results/PY_a3_traces.jsonl`. Code: `py_rig.py` (`curve3`, `check3_a3`, `run_g3`, `amend3`, `amend3_report`,
`amend3_p2`). The four cycles agree to 2e-4 in CL, so the runs are periodic.

**Variants per case (11):**
- closures: PCHIP (base), clamped spline, PCHIP with the snapshot at +2 and at -2 deg;
- slope windows: 0.004 T and 0.02 T;
- alpha shifted by +2 and -2 deg;
- stroke amplitude at +3 % and -3 % (the frozen floor);
- reading B.

The visible curve is a smoothing spline at 0.008 deg rms, sampled every 0.0006 T, with C1 Hermite joins.

**Check 3** passed on every variant:

| check | result |
|---|---|
| digitised samples | 0.049 deg at most (G-hi A), 0.08 deg at most over all variants |
| rate integral against the angle change, in each window | 0 to 1e-5 deg |
| pitch angle and rate at reversal | continuous; except the +-2 deg shift variants, which carry a 4 deg angle step by construction (amendment 3: the whole alpha(t), nodes included) |

To hold 0.1 deg, the commanded curve follows the reading's blips where dashed lines cross the bold line
(t/T 0.076, 0.18, 0.28, 0.34, 0.42). Those blips show as spikes in the strip traces. Smoothed through them (check 3
then fails at 0.34-0.42 deg), the stroke means move by at most 0.002 in CL (`py_a3_diag_smooth`).

### Stroke-mean CL and ratio (strip / stated measured), bracket = union of the 11 variants

| case (measured) | inflow on: CL, ratio [bracket] | inflow off: CL, ratio [bracket] |
|---|---|---|
| G-hi (2.09) | 2.103, **1.006** [0.950, 1.064] | 2.302, **1.101** [1.040, 1.164] |
| G-mid (1.71) | 1.845, **1.079** [1.019, 1.141] | 2.139, **1.251** [1.181, 1.322] |
| G-eff (1.20) | 1.457, **1.214** [1.137, 1.287] | 1.765, **1.471** [1.390, 1.554] |

What sets the bracket:
- The amplitude +-3 % sets it in every case except G-eff inflow on, where the alpha +-2 deg shift sets it.
- Without the amplitude and shift variants, closure, window and reading together move the ratio by at most 0.004.

### Classification against the frozen text

| | bands checked | verdict |
|---|---|---|
| **P1** (ratio in [1.25, 1.90], G-hi and G-mid, both inflow settings) | G-hi is below 1.25 under both settings (whole bracket at most 1.164); G-mid inflow on is below (at most 1.141); G-mid inflow off straddles 1.25 | **failed** |
| **Rival** (ratio in [0.85, 1.15], G-hi and G-mid, both settings) | G-hi inflow on and G-mid inflow on are inside; G-hi inflow off straddles 1.15; G-mid inflow off is above (at least 1.181) | **failed** |
| **P2** (amendment 3's metric, before t_c) | rotation start taken as alpha's minimum on [0.25 T, t_c] | **failed** in all 8 readings |
| **P3** | K not reconstructable | **not decided** |
| G-eff (no prediction) | the strip reads 1.21-1.47 times the measurement | reported |

P2 in detail, rotation start at t/T 0.409 (G-hi) and 0.279 (G-mid):
- The first clause holds. The share of the strip's excess over the measurement on [0, t_c) that falls in t/T
  0.2-0.45 is 0.98 / 0.97 (G-hi, inflow on / off) and 0.52 / 0.67 (G-mid).
- The second clause fails. From the rotation start to t_c the strip reads above the measurement:
  - mean excess +0.29 / +0.50 (G-hi), +0.08 / +0.47 (G-mid);
  - from the paper's 0.33: G-hi inflow on -0.05, everything else positive.
- Both closures give the same verdict. A first pass of the report took the rotation start as the minimum on
  [0.05, t_c], which put G-hi's start at 0.05, before its mid-stroke peak. Those rows (`py_a3_P2`) are superseded by
  `py_a3_P2_final`.

**Outcome rule that applies: "Otherwise: not decided by these data."**
- "Over-prediction shown" needs P1 to hold, and P1 failed.
- "No over-prediction" needs both G ratios inside [0.85, 1.15] under both settings; G-mid inflow off is outside and
  G-hi inflow off straddles.

Plainly: with inflow on, the strip solver matches the measured high-lift and intermediate wings to 1-8 % (brackets
inside the rival band). With inflow off it over-predicts by 10 % and 25 %. Neither is the 1.25-1.90 over-prediction
the PX hover gap (1.59) needs.

### The figure

`figures/PY_traces.png` was redrawn and opened. Top row: the commanded alpha (base PCHIP), the digitised samples and
the other accepted variants. Bottom row: measured CL(t) against strip CL(t), inflow on and off, with the PCHIP line
and the band to the spline (the band is thin). Checked against the rows: the legend means equal `cl_mean`.

Visible in the traces:
- G-hi and G-mid inflow on track the measured curve through mid-stroke.
- Near t/T 0-0.05 the strip is below the measurement (G-hi measures 0.6-1.4 there; the strip reads about 0).
- Around t_c and through the rotation the strip peaks at 2.6-3.4 while the measurement falls.
- Added mass is not in the strip force (stated in the frozen text), so the traces near reversal are not comparable.

### Measured, inferred, not checked

- **Measured:** every ratio, bracket and P2 number above; check 3; the blip sensitivity.
- **Inferred:** that the bracket covers the reconstruction error. It is set by the frozen +-3 % / +-2 deg floor; the
  closures themselves move the ratio by at most 0.4 %.
- **Not checked:**
  - Re dependence (the strip law's tables hold at 6e4; G runs at 4.9e3);
  - why the strip peaks inside the rotation: the rotational-circulation term with c_rot = pi(0.75 - 0.25) is the
    likely source, but this was not isolated;
  - G-hi's measured lift at stroke start, which the strip misses;
  - K (not reconstructable).
