# PX: is the flapping hover (and swim) right? An outside solver on the machine's own stroke (pre-registration)

2026-11-29. The user: the flapping flight and swim are doubted; before the mission is made harder, make sure the
unconstrained machine succeeds under ideal conditions in something other than this project's own fluid model. Every
P-stage result (P1 to P4, PC) stands on `dytiscidae/physics/fluid.py`, a quasi-steady strip solver (not CFD), in a
regime its own notes list as extrapolation (`docs/model_validity.md`; `results/S0b_probes.md` l.382-410).

## What was read before any outside number

- **The strip solver's own record in the held hover** (`px_strips.py`; hull fixed, 4.5 Hz, amp 0.84): vertical force of
  the four wings 28.2 N (1.218 W); the mean of dynamic pressure x strip area is 12.64 N, so the vertical-force
  coefficient on the solver's own dynamic pressure is **2.23**. 83 % of the dynamic pressure is at 30 to 50 deg of
  incidence, where the solver's normal-force coefficient is 3.3 to 3.4; the robofly fit's resultant there
  (`experiments/robofly/run.py`: CL = 0.225 + 1.58 sin(2.13 a - 7.2), CD = 1.92 - 1.55 cos(2.04 a - 9.82)) is 2.06 to
  2.48. On that reading the hover lift is about a third above a steadily revolving wing at Re 136.
- Switching terms off, held (`results/PV_held.jsonl`): lift 1.193 W as run, 1.202 W without the unsteady terms, 1.329 W
  without the per-machine inflow. The lift is the table's steady force.
- Reduced frequency pi f c / U about 0.59 (extrapolating by the validity table); Re about 8e4 to 1e5.
- The aerodynamic surface the strips carry (built panels): a thin plate, 4 % camber, chord 0.2576 m, from 0.11 to
  0.66 m along the span from the shoulder, 8 strips; the feather axis 35 % of the chord behind the leading edge. The
  2 cm collision box is not the aerodynamic shape.
- **Reference for the comparison** (`px_export.py` -> `results/PX_ref_hover.json`): the fore-left wing's rigid motion in
  the hull frame from the model's own kinematics (half-beat ramp from rest, 4 beats, every 0.5 ms), and the strip
  solver's force, shoulder moment and fluid power on that wing. Last two beats: vertical force 6.956 N with the
  per-machine inflow, 7.403 N without (power 57.3 / 62.9 W, shoulder moment peak 10.8 / 11.7 N m).

## The outside solver

OpenFOAM v2412 (`../.cfd`, pixi), three-dimensional, incompressible, time-accurate. One rigid wing (the thin 4 %
cambered plate above, a stated small thickness) in still air, the whole mesh moving with it as a solid body through the
tabulated motion of `PX_ref_hover.json` (no overset). Then the fore and hind wings of one side together (overset), for
the interference the strip solver cannot have. Cases outside the repo in `../.cfd/cases/PX`; code, rows and notes in
`experiments/flapper/px/`.

## Qualification of the outside solver (before its hover number counts)

X2's solver failed its own qualification (attached-flow transition, windows cut by a time cap). Here separation is
fixed at sharp edges; that is easier and still has to be shown, with the same mesh family, closure and time-step rule
as the hover case:

- **Q1 revolving plate, Re 136** (laminar): a rectangular plate of R/c 2.9 revolving at fixed incidence 30, 45 and
  60 deg, third revolution or a stated steady window: CL and CD each within 15 % of the robofly fits above.
- **Q2 revolving wing at Re 1e4 to 1e5, 40 deg**: against the measured figures quoted in `RESULT_W5_separated.md`
  (pigeon wing, Usherwood 2009: vertical coefficient 1.48 to 1.49, horizontal 0.86 to 1.02; the flat card), with the
  geometry difference stated: vertical coefficient within 15 %, horizontal within 30 %.
- **Q3 mesh and time step**: on the hover case, one refinement of the near-wing mesh and a halved time step each move
  the cycle-mean vertical force and power by under 5 %.
- Averaging windows are fixed before the run and not cut short; a case that cannot finish its window is reported as
  not run.

Every validation target is a revolving wing. **Stroke reversal, the flip and the wing meeting its own wake are
unvalidated**: no measured reciprocating trace at this Reynolds number is in the repo.

## What is compared, and the verdict bands (written from stored rows, before any outside number)

Same rigid motion in both solvers. r = outside solver / strip solver, cycle-mean vertical force on the one wing over
the last two of four beats; the strip figure is the one without per-machine inflow (7.403 N), the one with it
(6.956 N) is the bracket.

The free hover flies where the held strip lift is 1.19 W (amp 0.84); held strip lift is 1.36 W at the command ceiling
(amp 0.90, the range the clearances were checked over) and 2.0 W at amp 1.117.

- **r >= 0.88**: the hover stands inside the checked amplitude range.
- **0.59 <= r < 0.88**: it needs more amplitude than the clearances were checked for (or more frequency): not
  established, and the flight rows are re-run at the corrected lift before anything is built on them.
- **r < 0.59**: the hover as designed does not fly.

Reported beside it: the force through the beat (both solvers, one figure), fluid power (r_P), the shoulder moment peak
against the 96 N m motor band, the horizontal force, and for the pair the fore and hind wing's vertical force against
the single wing's.

The swim (0.7 Hz, wings in water at depth, at rest and at 0.38 m/s) follows the hover with the same machinery; it
also adjudicates the default against the wetting added-mass bookkeeping, which disagree by up to 2x.

Films: vorticity on cut planes, sampled by the solver and drawn with matplotlib (the environment has no ParaView).

No P-stage number is corrected until this is read.
