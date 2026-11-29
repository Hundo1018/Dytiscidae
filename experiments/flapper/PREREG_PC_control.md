# PC: control, after the chain (diagnosis first, then pre-registration)

2026-11-29. The user, after P4: of the limits to add back, first the hard contact at touchdown and take-off (3) and
the heading (4): "do the control well and elegantly first". Nothing here changes the machine.

## Diagnosis: where the hard contact comes from (2026-11-29; no setting chosen)

**The body's per-beat motion is pitch, not heave.** Hop on the beach at the frozen stroke (`pcd_base`,
`results/PC_d1.jsonl`), in the hold, about the beat mean (95th percentile, 20 ms samples): pitch 8.8 deg, roll 0.3 deg,
yaw 0.6 deg, hull-origin vertical speed 1.30 m/s. The hull origin is 0.22 m behind the CoM: 8.8 deg at 4.5 Hz is
4.3 rad/s, 0.95 m/s there. The "+-1 m/s heave" of PL and P2b is this pitch read at the hull origin. At the columns,
0.62 m from the CoM, it is about +-2.6 m/s up and down: the feet, not the CoM, arrive fast.

**Why it pitches.** All four wings sweep forward and back together (`hind_phase` 0, `lr_phase` 0). Held, the hull
takes a fore-aft force of 71 N peak (3.1 W) at hover amplitude, applied through wings whose mass sits 0.36 m over the
CoM (`results/PC_held.jsonl`, 12 rows):

| stroke phasing (held, amp 0.84) | lift (W) | peak fore-aft force on the hull (N) | wing to wing (m) |
|---|---|---|---|
| all four together (frozen) | 1.193 | 71 | +0.071 |
| right half a beat after left | 1.196 | 4 | +0.106 |
| hind half a beat after fore | 1.196 | 4 | -0.251 |
| diagonal (both) | 1.196 | 4 | -0.251 |

Lift is the same in all four (also at amp 1.0 and 1.117). The fore-aft reaction cancels when the sum of the four
phases is zero and the yaw reaction when the left sum equals the right sum; both together need each side's fore and
hind wing half a beat apart, and those two wings then pass through each other by 0.25 m. So the choice is between a
pitch reaction (frozen) and a yaw reaction (left against right).

**Left against right, free** (`pcd_lr180`, `results/PC_d1.jsonl`; `results/PC_d2.jsonl` with the amplitude clip
widened, flagged diagnostic): per-beat pitch falls to 1.6 deg and yaw rises to 10 deg. At the frozen amplitude range
(0.9: 1.36 W held) it does not leave the ground (CoM never more than 0.19 m over standing, contact in 6 % of the
steps). With the range widened to 1.1 and 1.3 it rises to 1.2 m, the heading runs from -13 to 154 deg, and it comes
down at 19 to 69 W within 3 s of leaving. The first d2 run was void (the command clip in `HoverE` still held 0.9; kept
as `results/t5e/PC_d2_clipped_void.jsonl`). So the antiphase stroke is not a switch: it needs a third more amplitude
than the clearance was checked for, and a yaw law that does not exist. Why the free lift falls so far below the held
lift is not explained (a 10 deg yaw recoil accounts for a third of it at most). It is set aside, not ruled out.

Foot speed does not fall with frequency either: the pitch angle goes as the stroke amplitude A, the foot speed as
A f, and lift as (A f)^2.

**Tips first, measured** (`pc_drop`, `results/PC_drop.jsonl`, 24 rows; no flight). The machine released over the
beach, the first point closing at 1.8 to 2.3 m/s (the placement leaves 0.25 m of fall, so the three release speeds
collapse to one; that is the feet's speed in a landing):

| | peak contact (W), contact time constant as built | twice that |
|---|---|---|
| wings raised (on the skids, as every landing so far) | 49.6 to 59.0 | 28.4 to 34.3 |
| wings in the crawl's stance pose, stroke hinge as stiff as built | 15.5 to 16.6 | 8.0 to 10.1 |
| same, stroke hinge at 0.10 of its stiffness | 12.6 to 19.3 | 7.4 to 11.1 |
| same, 0.03 | 14.3 | 8.0 to 9.3 |

On the tips the peak is 3 to 4 times lower at the same closing speed, at both time constants; the softer hinge takes
the skids' second touch from 15 W to 5 W but not the tips' first (13 to 14 W: the wing's own mass meeting rigid
ground). The peak in weights depends on the contact time constant by a factor of 1.7; the closing speed does not.
