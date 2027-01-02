# A machine built whole, and its two sides told apart (2026-12-28)

The first rung only: the body is held fast. Nothing here turns freely in roll or yaw, and nothing enters `worth`.

`whole3.py` builds both sides of a machine as sheets of their own in a box with no mirror; `trial3.apart` tells the two sides different
things and reads the roll and the yaw that gives. All numbers: in air, 12 cells a wing length, the processor, each start as `trial3.begin(name, best=True)`,
the wings and boxes of `design3.py` at commit fb11b08. Every arm's beats are in `/home/claude/results/whole12/starts.json` (not in the repository).

## How it was read

Two beats held, then five arms from that one state (`evaluate3.Kept`): told nothing; the side y > 0 widened by 0.1 and the other narrowed by 0.1,
and the opposite; the middle of the side y > 0 shifted by 0.1 rad and the other's by -0.1, and the opposite. Six to eight beats an arm, until
the greater of roll and yaw stands still (`told`). A moment is half the difference of a pair, about the centre of mass; yaw is about the
hover's force, roll about the way ahead of it (`flown`'s), by the right hand. Only the greater of the two was judged for settling: the lesser is
read over the same beats, and its standard error says how well (the alcid's yaw when widened still drifts, for one).

| start | told apart | roll, yaw (1e-6 N m) | standard error | rad/s2 (roll, yaw) | told nothing | half the pair's sum | beats (read from) | answers |
|---|---|---|---|---|---|---|---|---|
| dragonfly | wider | +1162.6, -304.7 | 15.7, 39.4 | +93, -57 | -0.007, -0.021 | -0.016, -0.011 | 6 (2) | True |
| dragonfly | shifted | None (last beats -48.0, +99.5) | 14.9, 11.0 | None | +0.005, +0.019 | +0.009, -0.021 | 8 (4) | None: it still drifts |
| alcid | wider | +424.2, -58.9 | 3.8, 27.8 | +95, -63 | +0.020, +0.012 | -0.013, -0.053 | 6 (2) | True |
| alcid | shifted | None (last beats -16.0, +109.6) | 4.7, 22.3 | None | -0.003, -0.022 | -0.018, -0.031 | 8 (4) | None: it still drifts |
| flyingfish | wider | +590.1, -129.4 | 9.6, 22.4 | +94, -140 | -0.010, -0.038 | -0.010, -0.013 | 6 (2) | True |
| flyingfish | shifted | None (last beats -183.3, +159.0) | 11.2, 19.2 | None | -0.022, -0.050 | +0.007, +0.039 | 8 (4) | None: it still drifts |
| bat | wider | +626.8, -66.6 | 7.5, 33.1 | +473, -27 | +0.017, -0.031 | +0.005, -0.015 | 6 (2) | True |
| bat | shifted | None (last beats +50.4, -283.3) | 14.5, 35.5 | None | -0.004, -0.118 | +0.014, +0.029 | 8 (4) | None: it still drifts |
| manta | wider | +550.6, +88.8 | 4.5, 5.7 | +170, +76 | +0.003, +0.020 | -0.009, +0.008 | 7 (3) | True |
| manta | shifted | None (last beats +5.7, +41.7) | 2.3, 9.5 | None | +0.002, -0.004 | +0.002, -0.012 | 8 (4) | None: it still drifts |
| hawkmoth | wider | +1565.6, +81.4 | 8.7, 19.3 | +1177, +26 | +0.015, -0.046 | +0.020, +0.018 | 6 (2) | True |
| hawkmoth | shifted | +13.7, +502.6 | 10.8, 23.1 | +10, +161 | +0.015, -0.046 | +0.001, -0.036 | 6 (2) | True |
| delfly | wider | None (last beats +69.5, +15.0) | 22.9, 2.9 | None | +0.002, -0.022 | +0.007, -0.007 | 8 (4) | None: it still drifts |
| delfly | shifted | None (last beats +5.8, +149.2) | 10.1, 209.7 | None | +0.002, -0.022 | +0.003, +0.016 | 8 (4) | None: it still drifts |
| butterfly | wider | +428.6, +227.5 | 12.6, 52.8 | +58, +165 | +0.123, +0.404 | -0.042, +0.096 | 6 (2) | True |
| butterfly | shifted | None (last beats -451.4, +7.8) | 28.9, 45.3 | None | +1.049, +1.351 | +0.040, +0.235 | 8 (4) | None: it still drifts |
| beetle | wider | +589.4, +634.6 | 16.3, 20.2 | +346, +242 | +0.012, +0.025 | +0.009, +0.034 | 7 (1) | True |
| beetle | shifted | None (last beats -208.4, +361.9) | 1.7, 27.7 | None | +0.029, +0.071 | -0.003, -0.034 | 8 (4) | None: it still drifts |
| jellyfish | either | None | | None | | | | None: half-turn: its images stand round an axis, not across a mirror; it has no left and right side to tell apart |
| rotor | either | None | | None | | | | None: half-turn: its images stand round an axis, not across a mirror; it has no left and right side to tell apart |

What it says:

- Widened apart, eight of the nine machines that can be built whole roll, by 58 to 1,177 rad/s2 for a tenth more on one side and a tenth less on the
  other. The delfly had not settled after eight beats: no reading.
- Shifted apart, only the hawkmoth settled within eight beats: it yaws, 161 rad/s2. The other eight have no reading. Their last beats are
  given so that nobody takes None for nought; eight beats was a cap of cost, not a finding.
- Told nothing, no machine rolls or yaws by more than 1.4e-6 N m (the butterfly, which grows to that by its eighth beat; the other eight at most
  1.2e-7), and the opposite telling gives the opposite to within 2.4e-7. The least answer that counted is 4e-4. With the telling left out
  (`APART["heed"] = 0`) all five arms agree to the last bit (`tests/test_turn3.py`).
- The turn rates are of a held body: what turning itself does to the moment (damping) is not in them.

Half the difference of each pair, beat by beat after the telling began, 1e-6 N m:

```
dragonfly  wider   roll    +664   +1183   +1111   +1140   +1190   +1188
dragonfly  wider   yaw     -132    -457    -266    -290    -231    -279
dragonfly  shifted roll     +94     -41    -100      +3     -36     -54     -80     -73
dragonfly  shifted yaw     +617     -70     +89    +120    +115    +114     +85     +63
alcid      wider   roll    +249    +419    +438    +425    +415    +423
alcid      wider   yaw      +66     -18     -10     -20     -93    -153
alcid      shifted roll     +63     -17     -28      -4     -10     -17     -17     -32
alcid      shifted yaw     +574     +13     +24     +98     +78     +74    +102    +196
flyingfish wider   roll    +214    +575    +625    +595    +576    +579
flyingfish wider   yaw     +411     -45    -129    -158    -174    -141
flyingfish shifted roll    -533    -326    -132    -140    -200    -185    -191    -200
flyingfish shifted yaw    +1027     +99    +269    +222    +117    +123    +158    +175
bat        wider   roll    +362    +640    +625    +598    +634    +636
bat        wider   yaw     +134     -31      -7     -33     -69    -193
bat        shifted roll     -57     -14     -10     +10     +62     +23     +74     +83
bat        shifted yaw      +64    -159    -173    -194    -218    -322    -390    -292
manta      wider   roll    +243    +628    +538    +565    +552    +553    +545
manta      wider   yaw     +563     -34    +106     +74     +95     +80     +88
manta      shifted roll    -268      +2     +14     +12      +8      +0      +0      +8
manta      shifted yaw     +327    +136     +14     +22     +23     +39     +53     +72
hawkmoth   wider   roll    +913   +1564   +1585   +1535   +1580   +1564
hawkmoth   wider   yaw     +516     +80     +90    +114      +9    +115
hawkmoth   shifted roll    -525     +34     +37     +20      -4     -18
hawkmoth   shifted yaw     +690    +432    +566    +536    +500    +479
delfly     wider   roll    -237    -141     +75    +136    +107     +61     +31     +13
delfly     wider   yaw      -12     -16      +0      +7     +10     +15     +20     +22
delfly     shifted roll     +74     +33     -35     -29      -5     +17     +25     +21
delfly     shifted yaw    -1683    -926    +808    +829    +431     -35    -267    -212
butterfly  wider   roll    +478    +411    +450    +460    +391    +431
butterfly  wider   yaw     +778    +163    +373    +335    +111    +155
butterfly  shifted roll    -245    -295    -341    -373    -393    -474    -507    -510
butterfly  shifted yaw     +380     +86    +178     +16      +7    -103     -49    +168
beetle     wider   roll    +670    +613    +556    +554    +563    +563    +607
beetle     wider   yaw     +642    +682    +606    +565    +593    +634    +720
beetle     shifted roll    -307    -213    -217    -202    -208    -213    -210    -209
beetle     shifted yaw     +506    +492    +398    +311    +291    +359    +418    +430
```


## The known answer

The whole box is the half box and its image node for node, so the flow should be the same but for rounding. Each whole machine told nothing against its
half with the mirror, over beats 3 and 4:

| start | force off, of the lift (two beats) | drives' power | power to the fluid | nodes half, whole | ms a step half, whole (wall, shared) |
|---|---|---|---|---|---|
| dragonfly | 0.04%, 0.05% | -0.29%, -0.29% | -0.05%, -0.06% | 43520, 87040 | 29, 65 |
| alcid | 0.01%, 0.01% | -0.17%, -0.23% | -0.01%, -0.00% | 31232, 62464 | 16, 32 |
| flyingfish | 0.18%, 0.23% | -1.10%, -1.20% | -0.33%, -0.42% | 34944, 69888 | 22, 76 |
| bat | 0.03%, 0.06% | -1.47%, -1.37% | +0.03%, -0.08% | 34176, 68352 | 14, 83 |
| manta | 0.25%, 0.12% | -0.07%, -0.05% | -0.34%, -0.19% | 34176, 68352 | 12, 23 |
| hawkmoth | 0.45%, 0.41% | +15.19%, +15.36% | -0.25%, -0.25% | 38400, 76800 | 15, 37 |
| delfly | 12.04%, 9.04% | -1.29%, -1.34% | -7.88%, -11.37% | 43392, 86784 | 22, 33 |
| butterfly | 10.58%, 7.90% | +64.71%, +65.57% | -5.31%, -3.57% | 48128, 96256 | 16, 76 |
| beetle | 0.00%, 0.00% | +0.00%, +0.00% | +0.00%, +0.00% | 38272, 76544 | 22, 41 |

(The milliseconds are wall time on a machine shared with three other jobs, so they compare badly between starts. In processor time, run one after the
other: hawkmoth 26 and 41 ms a step, dragonfly 43 and 58, delfly 29 and 48, so a whole machine costs 1.3 to 1.9 times its half (1.9 in an earlier run of the hawkmoth), with twice the nodes.)

**The gap is contact between the roots, not the build.** With the sheets' contact switched off (`Shell.push = 0`) hawkmoth, dragonfly and
delfly agree with their halves over each of six half beats: force within 4e-5 of the lift (delfly's first half beat 4e-4, while it starts), the drives' power within 1.3e-5 (3.4e-5),
the fluid's within 1e-5 (2e-5), and it does not grow. With contact on, a point nearer than half of `gap` to the mirror is pushed off the
mirror; built whole, it is pushed off every point of the other side within `gap`. `gap` is 2.5 cells on every grid, a fifth of a wing at 12
cells and a twentieth at 48. At 12 cells that moves the delfly's lift by 12 %, the butterfly's by 11 %, and the drives' power of the butterfly by 65 % and
the hawkmoth's by 15 %. Neither contact is known to be the right one. Until 48 cells has been read, a number of those three at 12 cells carries that doubt, half or whole.
(Later the same day the mirror's law was changed to the other one: the last section.)

## Which cannot be built whole

`jellyfish` and `rotor` (kind `half-turn`): their images stand round an axis, so there is no left and right side. The delfly has a second mirror
(`mirror-z`); it is unfolded there first (`design3.unfold`, as `trial` flies it) and then built whole, four sheets.

## Not done

(As of 2026-12-28.  Free roll and yaw, and water, are in the section of 2026-12-29 at the end.)  One grid; no run on a card (the kernel's
text changed, so `known3` has to be passed again before a paid run); shifts read for longer than eight beats.

## What the main line ran again before taking this in (2026-12-28)

Everything above is the report of a subagent. Run again on c8e8955 with these files laid over it (so with the wider patches of `design3.py`, under which a
start is bit for bit what it was): `tests/test_turn3.py`, `test_flow3.py`, `test_evolve3.py`, `test_observe3.py`, `test_attitude3.py`: green. The twelve
mutations proposed, each once: caught, each by the check that names the fault. Not run again: the table of the nine starts and the half-against-whole
table (`results/whole12/starts.json` was written with `design3.py` of fb11b08). Nothing was on a card.

The gap between half and whole with contact on stays open. What differs: built as a half, a point is pushed when it stands nearer than half of
`gap` to the mirror's plane, by what one point of its own mass there would push with; built whole, it is pushed by every point of the other side within
`gap`, the held ones at the other root among them. Where the sheets stand at rest (`python experiments/field/near_rest.py`, air, the starts as they
are; the share of a start's free points within reach):

| start | 12 cells: of the mirror's plane, of another of its sheets | 24 cells | 48 cells |
|---|---|---|---|
| jellyfish | 0, 0.25 | 0, 0.12 | 0, 0.06 |
| dragonfly | 0, 0.83 | 0, 0 | 0, 0 |
| beetle | 0, 0.10 | 0, 0 | 0, 0 |
| the other eight | 0, 0 | 0, 0 | 0, 0 |

- No start has a free point within the mirror's reach at rest, on any grid: built as halves, their roots are pushed only while they move.
- Built whole at 12 cells, the butterfly's and the delfly's free points nearest the root stand 1.9 cells from the held points of the other side (1.6 and
  0.3 cells from the plane), inside the 2.5: pushed at rest, as the half is not. At 48 cells they stand 7.5 cells apart and are not. The hawkmoth's stand
  3.1 cells apart at 12: its gap comes while it beats.
- At 12 cells 83 % of the dragonfly's free points stand within reach of its other wing at rest, and a quarter of the jellyfish's, built either way: on
  that grid their numbers are of sheets that push each other all the time. At 24 and 48 cells only the jellyfish has any (12 %, 6 %).

So the doubt is of the 12-cell grid, which is used for rehearsing the drivers and for nothing that is ranked; at 48 cells no start but the jellyfish is within
reach at rest. Not known: what the two ways of pushing differ by at 48 cells while the wings beat (a half against a whole there needs a card).

## One contact for both builds (2026-12-28, afternoon)

Read at 48 cells on a card that noon (`RESULT_CHECK48.md`, W): the butterfly built whole stood 5 to 7 % of its lift from its half and its drives spent 55 %
less; the delfly 0.7 and 2.6 % in beats 3 and 4, growing. Two builds of one machine were two machines wherever wings clap.

**What was changed** (`flow3.h`, `shell_step`). A mirror no longer pushes by a law of its own (a point nearer than half of `gap` to the plane was pushed
straight off it, as by one point of its own mass). A sheet that stands for its image in a mirror (`Shell.wall`) is now met as that image is: every
point of the image pushes as a point of another sheet does, by the one law there was already for two sheets. For a wall that is a plane of symmetry
this is the method of images (the ghost particles of particle methods): what a point feels from across the plane is what the other half would do to
it. The images are those of the sheet that pushes, so a sheet that stands across the mirror whole (a tail) is taken once. Nothing was fitted: no
number was added, and `gap` and `push` are what they were.

**Whole against half, 12 cells, air, told nothing, four beats** (`whole3.py same`; the greatest over the beats; before: 81704af; `results/contact12/`):

| start | force off, of the lift: before, after | drives' power: before, after | power to the fluid: before, after |
|---|---|---|---|
| butterfly | 1.3e-1, 4.1e-5 | 6.5e-1, 2.5e-6 | 6.2e-2, 6.0e-6 |
| delfly | 2.4e-1, 5.0e-4 | 1.3e-2, 3.5e-5 | 1.1e-1, 2.8e-5 |
| hawkmoth | 4.4e-3, 1.2e-5 | 1.5e-1, 4.3e-6 | 2.5e-3, 1.0e-5 |
| flyingfish | 2.4e-3, 1.7e-5 | 7.2e-2, 3.9e-6 | 4.2e-3, 8.9e-6 |
| bat | 1.1e-3, 1.1e-5 | 1.5e-2, 2.8e-6 | 1.1e-3, 1.8e-6 |
| manta | 2.6e-3, 1.7e-5 | 1.1e-3, 2.5e-6 | 3.4e-3, 1.0e-5 |
| dragonfly | 9.4e-4, 1.5e-5 | 3.4e-3, 1.8e-6 | 6.0e-4, 4.3e-6 |
| alcid | 1.1e-4, 1.1e-5 | 2.3e-3, 5.0e-6 | 8.3e-5, 3.8e-6 |
| beetle | 1.6e-5, 1.6e-5 | 3.4e-6, 1.9e-6 | 6.6e-6, 6.6e-6 |

After the change the nine agree as they did before only with contact switched off (4e-5, 1.3e-5, 1e-5 above). The delfly is ten times the others in
force: it is also the start whose reading moves most when anything is nudged (the grid changed by one part in a million, 12 to 12.00001 cells, moved
its force by 3e-5 to 1.5e-4 in two beats, the butterfly's and the hawkmoth's by 1e-6 to 7e-6).

**What it did to the numbers** (`whole3.py moved`, the same two runs). The machines built whole read what they read before, to the last digit, but
for the delfly. The halves moved to where the wholes stood: the table's "before" column is by how much. So at 12 cells a half machine's drives spend
15 % more for the hawkmoth and 54 to 65 % more for the butterfly than they were read to. `jellyfish` and `rotor`, flown with every image a sheet of
its own and no mirror, read the same to the last digit. The delfly's whole machine moved too (force by 6 % of the lift in the first beat, the drives by
1e-4): not by the kernel, which does nothing new where there is no mirror, but because the box is cut by how far the half reaches when run dry
(`trial3.reach`), that reach changed from 9.03 to 9.00 cells in z, and the box lost a cell on each side. A delfly at 12 cells reads otherwise by that
much when its box's wall stands a cell nearer. Not looked into further; it is on the list of what is owed.

**At rest** (`near_rest.py`, now by the new rule): at 12 cells 6 to 8 % of the free points of dragonfly, butterfly, delfly and manta and 2 % of the
flying fish's stand within `gap` of a point of their own image (the held points at the root among them) and are pushed while at rest, as they were
when built whole; at 24 and 48 cells none of any start.

**Every reading says which rule it was read under.** `record3.CONTACT` is stamped on every row (`read.contact`), and `evolve3.stale` does not rank
a row without it with rows that have it. The 22 rows of the noon check and everything older are such rows. For most starts the two rules differ by
little at 48 cells (hawkmoth 0.3 % of force, alcid and dragonfly up to 0.02 %); for the butterfly by half its drives' power. Which is not known row by row,
so none is carried over.

**Checks.** `tests/test_turn3.py`: a whole hawkmoth and a whole butterfly (whose free points stand 0.1 cells from the middle plane) against their
halves in the fluid, force, drives and fluid within 1e-4 (they stand at 3e-6 to 6e-6; the drives' bar was 2 % before); with no fluid and a contact made
to reach from the flying fish's wing to its tail (10 cells), wing and tail of the half stand where the whole machine's do within a thousandth of a
cell (1e-5), the contact having moved the wing by 3.3 cells and the tail's push alone by 0.9. Mutations, each run once and caught by the check
that names the fault: a mirror that does not push as its image; images taken of the pushed sheet instead of the pushing one (a tail met twice); a
half turn's images not felt (its target moved); a row of the old rule ranked; the card driver's bar passing with nothing read, or by sign. The card's
compiler takes the kernel (NVRTC, two and four sheets and with the sea: no error, no warning).

**The card's chain, rehearsed on the processor** (`run_check48_card.py … small=1 cells=12 upto=same`, the driver and the bars of
`PREREG_CONTACT48.md`; `results/contact12/small`): the comparing step of G1 passed; a hawkmoth flown and swum deaf read 0.0 for `steer`, `faster`
and `veer`; the hawkmoth whole against its half stood at 3.4e-6, 1.9e-6 and 1.4e-6 over two beats, inside the bars (5e-3, 1e-3, 1e-3), and the chain
returned 0. The first rehearsal stopped in the new bar: its function had the name of a variable of the driver. Renamed; nothing else was changed
between the two.

**Not done.** Nothing here was on a card. The kernel's text changed, so the known answers have to pass on a card again before anything is paid for,
and whole against half has to be read at 48 cells under the new rule: `PREREG_CONTACT48.md` (four stages, 0.25 to 0.4 dollars estimated, not
approved). What the starts read at 48 cells under the new rule is not known; the butterfly's worth there (0.028 at noon) was read with drives
that spent twice what the whole machine's did.

## On a card at 48 cells under the one contact (2026-12-28, evening)

Approved by the user at 17:00, cap 0.6 dollars; bars in `PREREG_CONTACT48.md`, written before. One sandbox (sb-Rwnty5hQFnELQihcO7fNV3, commit df45e19,
`run_check48_card.py … cap=500 upto=same`), started 17:02:19 and over before 17:06:22: at most 243 s, at most 0.29 dollars (the chain itself counted
150 s). Output: `results/contact48/card`.

| | bar | read | |
|---|---|---|---|
| K | the known answers pass as the solver now stands | plates 0.947, 0.951; half sphere 1.45, 3.53; camber 0.345, 0.335; hawkmoth 14.3 mN; 19.7 G/s | passed |
| G1 | card and processor run one search, rows within 1 % | four rows, greatest difference 0.01 % (worth), against `results/contact12/g1_cpu` | passed |
| D | machines flown and swum deaf read 0.0 | hawkmoth, bat, manta: `steer`, `faster`, `veer` 0.0 | passed |
| W2 | whole against half, every beat: force within 0.5 % of the lift, drives and fluid within 0.1 % | below | **not passed** |

(The processor's side of G1 was run again with this code before the card was asked for: alcid, 12 cells, four designs, each row stamped
`read.contact`. Against the folder read under the old rule: the same four designs, lift/weight within 0.11 %, lift a watt 0.29 %, worth 0.03 %.)

**W2, whole against half, 48 cells, air, told nothing, beats 1 to 4** (`same.json`; its `raw` has every force vector):

| start | force off, of the lift | drives' power | power to the fluid | side force of the whole, of the lift |
|---|---|---|---|---|
| alcid | 2e-6, 9e-6, 2e-5, 1.3e-4 | -1e-6, 4e-8, -9e-7, 1.4e-5 | -2e-6, 8e-8, -5e-6, 2.1e-5 | up to 1e-4 |
| dragonfly | 3e-6, 5e-6, 6e-5, 1.8e-4 | -3e-6, -1e-5, 4e-5, -8e-5 | 3e-7, -5e-6, 3e-5, -1.3e-4 | up to 8e-5 |
| hawkmoth | 3e-7, 2e-5, 1e-5, 3.3e-3 | 3e-7, -3e-6, 4e-5, -9.4e-4 | -3e-7, 7e-6, 3e-5, -8.7e-4 | 1.4e-4 in beat 4 |
| delfly | 1e-5, 2e-5, 7.4e-3, **2.5e-2** | 2e-5, 2e-5, -4e-6, **2.4e-3** | -1e-6, 4e-6, 9e-5, **1.3e-3** | 2e-4 in beat 3, 1.1e-2 in beat 4 |
| butterfly | 6e-7, **3.5e-2, 1.0e-1, 3.4e-2** | -5e-7, **4.5e-3, -1.5e-2, 4.9e-3** | -1e-6, **3.3e-2, 2.3e-2, 4.0e-2** | 1.0e-2, 3.4e-2, 2.5e-2 in beats 2 to 4 |

What it shows, and what it does not:

- The change of the contact did what it was made for. Under the old rule (noon) the butterfly's whole machine spent 55 to 57 % less at its drives than
  its half from the second beat on; now the two are within 1.5 %.
- The two builds still part, beat by beat. Every start agrees in the first beat to 2e-5 or better and is further apart by the fourth: alcid and
  dragonfly by about a hundred times, the hawkmoth by ten thousand, the butterfly at once in its second beat.
- With it the whole machine gets a force to one side, which a half against a mirror cannot have: up to 3.4 % of the butterfly's lift and 1.1 % of the
  delfly's. The whole machine does not stay its own mirror image.
- The hawkmoth's and the delfly's numbers are those of noon to three digits (0.33 %; 0.74 and 2.55 %). At 48 cells neither comes within reach of the
  mirror, so the contact's change did nothing to them, and what parts them was never the contact. `RESULT_CHECK48.md` put the delfly's gap down to
  it; that was a guess, and wrong.
- Not known: whether a build parts from itself as far when the grid is changed by one part in a million. If it does, the flow at 48 cells takes
  any nudge and no two runs agree beat by beat; if it does not, the builds differ in something else, or the half's mirror holds a symmetry that the
  flow would lose. The bar had no such control. It was set from 12 cells, where the flow takes no nudge (the last section's table), and the
  pre-registration said so ("from one grid"); a bar on two runs has to stand beside what one run does against itself (`CLAUDE.md`, rule 13).

By what was written before the run, the full search does not start on this.

**The control, rehearsed and not yet run on a card** (`whole3.py same … nudges=1e-6,-1e-6,2e-6,-2e-6`, read by `whole3.against`; bars N1 to N3
in `PREREG_CONTACT48.md`, written before any result of it). On the processor at 12 cells (`results/contact48/null12`) butterfly and delfly both read
"a nudge": in the fourth beat the butterfly's whole stands 4.1e-5 of the lift from its half and its nudged wholes up to 4.5e-5 from the whole; the
delfly's 3.2e-4 and 4.3e-4. So at 12 cells the two builds are as near each other as a build is to itself. The same control gives what the search
needs anyway at 48 cells: by how much a half machine's reading moves when nothing but a millionth of the grid is changed, which every difference
between two designs read there has to be held against.

## W2 does not hold the search back (the user, 2026-12-28 18:12)

The control was not run. Asked why it was still wanted (18:08), the answer was that it was not: both things it was to tell can be had without
paying, and the bar it was to rescue was the wrong bar.

- The search flies half machines. A whole machine is used only where its two sides are told apart (roll, yaw), which is later work. Whether the
  whole parts from its half by sensitivity or by build does not bear on whether halves can be ranked against halves.
- What a reading at 48 cells scatters by is in the 22 rows of noon (`results/check48/card/search/designs.jsonl`, each with its forces beat by
  beat). Of the 19 whose lift settled: from beat to beat the settled lift scatters by 2.1 % at the median (1.0 to 13.5 %; butterfly 3.5 and 7.4 %,
  delfly 2.1 and 3.8 %, hawkmoth 2.8 and 7.6 %), and the error of the mean that the search ranks by is 0.71 % at the median, 4.3 % at the most.
  Over 36 settled series (air and held) the beats' lag-1 correlation, a line taken out, is -0.3 at the median, where independent beats would show
  about -0.2: the beats are no more alike than chance, so a standard error from them is not too small.
- So W2 asked two builds to agree in every beat within 0.5 % where one build's own neighbouring beats differ by 2 to 7 %. It could not have
  passed at 48 cells, and its failing says nothing against the half.

Still not known without the control: whether a whole machine's numbers at 48 cells can be trusted (to be read, with nudged runs, when roll and
yaw are); and whether a half reads a clapping machine's force low. Over beats 2 to 4 the butterfly's half reads 3.9 % less force than its whole,
over beats 3 and 4 the delfly's 0.3 % less: two starts, two or three beats, the low side.

The user's word: the bar was wrong and does not block the search. What follows from the scatter for the search itself is in
`RESULT_OBSERVE3.md` (the shape step takes a change only beyond its beats' scatter) and `PREREG_ROUND0.md`.

## Let go about every axis (2026-12-29)

Item 3 of the plan.  All on the processor at 12 cells a wing length; nothing was paid for.  12 cells is the rehearsal grid: the numbers
say whether the reading is sound, not what a machine can do.  Rows and looks: `/home/claude/results/whole_flown/` (not in the repository).

### What was looked up first, and what was taken

The problem: a body with two flapping sides, free in six ways, has to hold itself and go where it is told, by what it can do to its
strokes.  How that is done:

| way | what it is | here |
|---|---|---|
| an angle for each axis, each with its own loop, and a table of which stroke change turns which way (RoboBee: roll by flapping wider on one side, pitch by shifting the stroke's middle, yaw by a split cycle; Ma, Chirarattananon, Fuller & Wood 2013. DelFly Nimble: Karasek et al. 2018) | the plainest; three angles go wrong together when the machine has turned far about its up | the two stroke changes are the ones the machine already has; taken for those |
| holding which way the lift points and leaving the turn about it alone (reduced attitude: Lee, Leok & McClamroch 2010; Brescianini, Hehn & D'Andrea 2013) | a lean is a vector in the world, so it stays right whichever way the machine heads | taken for what is held: the first controlled flapping flights also left yaw alone (Ma et al. 2013) |
| a linear model of the machine read from flights, and its best gains (LQR) | needs a model that foretells a flight | not taken: fitted to 8 beats of round 0's flights it did not foretell the second flight (2026-12-29, item 1) |
| a learned policy | | not taken: the project's earlier one, 1,627 promotions, none past two stages |

No library does this inside the solver's own step, and what is written is some twenty lines of `steer` in `flow3.h`.  Yaw is left to the
machine: flapping wings damp a turn about the stroke's axis by themselves (Hedrick, Cheng & Deng 2009), and held, shifting the strokes'
middles apart gave a yaw that settled within eight beats for one start of nine (above).

### What was built

- `steer` of `flow3.h`: pitch and roll are how far the machine's own up leans the way it heads and to the side of that.  What it wants is a
  lean in the world, towards ahead and towards the side as they were when it was let go.  Roll is held by one side's flaps wider and the
  other's narrower (`B[99]`), with gains by the same rule as the pitch's: the machine's own moment of inertia about the way ahead
  (`whole3.inertia`), the moment a tenth of widening apart gives (read of the machine itself, held), and the same share of the beat's frequency.
- `trial3.flown(..., whole=True)`: the flight reading on a machine built whole.  Its roll is read first; then the run is put back to where
  the hover ended, and from there on it is told, brought to trim and let go at the very steps its half is, along every axis and about every
  axis.  From one state it is sent ahead and back (`steer`) and to one side and the other (`veer`).
- `trial3.swum(..., whole=True)`: a third pair of swims, the sides' flaps widened apart; the machine free to turn about z (`turn`, `headed`).
- `trial3.trial(..., whole=True)` and `evolve3.WHOLE`: every design with a left and a right side is run once more built whole, in air if its
  half held its pitch and stayed aloft, in water if its half swam.  `side` and `turn` count in `worth` (below).

### Three things that were wrong, found on the way

1. **The body's inertia about x and z.**  `evaluate3.Run.free` made them with the body's lean taken for radians (it is kept in degrees),
   and with no product of inertia between the two.  No reading was touched: nothing had been let turn about any axis but y, whose moment
   the lean leaves as it is.  The kernel now takes the body's own three moments and its lean (`leant`, `q[40]`).
2. **What the rig left behind** (CLAUDE.md, measurement rule 14, a second time).  At first the sides were told apart after the shift and
   brought back half a beat before the machine was let go.  The dragonfly start, sent to one side and to the other, then went 0.086 and
   0.044 m/s to the same side: a drift of 0.094 g beside an answer of 0.029.  With the run put back to where the hover ended, so that what
   is let go has never had its sides told apart, the same start goes +0.0444 and -0.0444 m/s and drifts 0.00001 g.  Taking the cause away
   took the effect away (rule 13).  The alcid's drift went from 0.013 to 0.0003 g, the hawkmoth's from 0.0002 to 0.00005.
3. **The count of moment of momentum drifts about the up.**  In a vacuum, with the sides told apart as far as they go, what the whole
   machine has about its up drifts by 2.5 % of the wings' swing a beat (1.9 % at 24 cells).  It is the sheets' own step: its forces turn
   nothing about where the points come to stand, and with x(new) = x(old) + v(new) the sum of m x cross v then changes by m v(new) cross
   v(old) a step.  Summed over the second beat that is +1.22 where the count drifted +1.14.  The body is given what the forces turn, not
   that.  It is nothing for a machine whose sides do the same; it is not mended, and a paid reading of a hard turn about the up carries it.

### The known answer: a whole machine sent ahead is its half

A machine built whole, free about every axis and with nothing to keep its sides alike, sent ahead and back, against the same start flown
as a half against its mirror (hover 10 beats, held 3, sent 5; 12 cells):

| start | `steer` whole, g | `steer` half, g | drift ahead whole / half, g | `veer`, g | to either side, m/s | drift to the side, g | up leant at most, rad | headed off at most, rad |
|---|---|---|---|---|---|---|---|---|
| hawkmoth | 0.087206 | 0.087202 | -0.08865 / -0.08864 | 0.0675 | +0.0804, -0.0802 | 0.00005 | 0.252 | 0.027 |
| alcid | 0.109690 | 0.109688 | -0.09638 / -0.09687 | 0.1025 | +0.0934, -0.0930 | 0.00027 | 0.211 | 0.192 |
| dragonfly | 0.087518 | 0.087516 | -0.07520 / -0.07521 | 0.0623 | +0.0444, -0.0444 | 0.00001 | 0.258 | 0.252 |

- Sent ahead, the whole machine reads what its half reads, to the fourth figure.  Its roll and its heading are free, and it does not use them.
- Sent to a side it goes to that side, and to the other as fast: a machine whose sides are each other's image has nothing to drift to a
  side by, and it drifts by 0.3 % of its answer at most.  That is a null the pair ahead has not got.
- Which way it heads is left alone.  The hawkmoth stays within 0.03 rad of where it headed; the alcid and the dragonfly, whose widened
  side also pushes it round (their `yaws_with`), turn 0.19 and 0.25 rad in eight beats while sent to a side.  They still go where they
  were sent, because what they want is a lean in the world.
- Flown deaf, the four flights are one flight and `steer` and `veer` read exactly 0.0 (`tests/test_turn3.py`).

### The eleven starts through the search's own trial

`whole3.py trial` (12 cells; rows `results/whole_trial/starts_{A,B}.json`, not in the repository): each start as the search reads it,
and every start with a left and a right side run once more built whole, in air if its half stayed aloft and in water if it swam.
The seconds are on two cores shared by two or three jobs: compare them with each other, not with anything else.

| start | left and right | aloft | `steer`, g | `side`, g | `faster`, g | `veer`, g | `turn`, g | `worth` as stored | seconds: air half / whole, water half / whole |
|---|---|---|---|---|---|---|---|---|---|
| hawkmoth | yes | 1.00 | 0.0872 | 0.0675 | 0.0011 | 0.0016 | 0.0057 | 0.471 | 290 / 625, 300 / 678 |
| alcid | yes | 1.00 | 0.1097 | 0.1025 | 0.0022 | 0.0004 | 0.0109 | 0.398 | 182 / 265, 191 / 511 |
| dragonfly | yes | 1.00 | 0.0875 | 0.0623 | 0.0033 | 0.0005 | 0.0088 | 0.396 | 310 / 644, 216 / 465 |
| bat | yes | 1.00 | 0.0752 | 0.0386 | 0.0043 | 0.0038 | 0.0565 | 0.454 | 187 / 526, 194 / 542 |
| manta | yes | 1.00 | 0.1761 | 0.0663 | 0.0121 | 0.0016 | 0.0227 | 0.381 | 166 / 335, 108 / 326 |
| butterfly | yes | 0.00 | – | – | 0.0003 | 0.0001 | 0.0130 | 0.032 | 270 / –, 368 / 623 |
| delfly | yes | 0.00 | – | – | 0.0053 | – | 0.0059 | 0.002 | 208 / –, 123 / 474 |
| beetle | yes | 0.00 | – | – | 0.0009 | 0.0030 | – | – | 481 / –, 281 / – |
| flyingfish | yes | 1.00 | 0.0760 | 0.0110 | 0.0000 | 0.0005 | – | – | 224 / 465, 210 / – |
| jellyfish | no | 1.00 | 0.5520 | – | 0.0023 | – | – | – | 200 / –, 131 / – |
| rotor | no | 1.00 | -0.0144 | – | 0.0002 | – | – | – | 207 / –, 271 / – |

- Every start that stays aloft as a half goes to the side it is sent to built whole (`side` 0.011 to 0.103 g).  The flying fish's
  is the smallest: it holds itself, and its lean moves it little.
- In water a whole machine turns, widened on one side, by ten times what its half veers across its way (`turn` median 0.0109 g against
  `veer`'s 0.0011).  `HALF["turn"]` had been written as 0.0011 with a source that did not exist; it is now that median.  `worth` above was
  stored with 0.0011, so it is higher than it will be.
- The butterfly and the delfly fall in air as halves and are not flown whole; they still turn in water.  The beetle falls and does not swim.
- The jellyfish and the rotor have no left and right side (their images stand round an axis), so nothing is run whole for them.

### What is not done, and what it costs

- 48 cells, and anything on a card.  The kernel changed again (`flow3.h`, `cross3.h`, `machine3.py`): the known answers and the deaf check
  have to pass on the card first (`deaf3.py` now flies and swims a machine built whole as well).
- A machine built whole has twice its half's nodes, and its flight is flown after its half's.  Over the eleven starts above the halves took
  5,118 s and the runs built whole 6,479 s more: a trial with them costs 2.27 times what it did, and a round at 48 cells more than its
  2.11 dollars by about that.  On a card the two may batch differently; that is measured in item 7, not here.
- Yaw is not held and not told.  A design is not asked to turn about its up on the spot.
- `HALF["turn"]` is typed from eleven starts at 12 cells, as `faster` and `veer` were; to be set again from the first round at 48 cells.
- The beetle start falls, whole and as a half: its shift is at the end of its reach in trim.

## A machine whose sheets stand round its up (2026-12-29, evening)

The user: a machine that can only push upward still goes where it is sent, by leaning.  Until now the jellyfish start was flown as a
half with its images about an axis, could not pitch in its box, and was sent "upward" (0.55 g, where the others read 0.03 to 0.11
ahead).  Now (`whole3.around`, `Run.about`; `Shell.fore`, `B[146]`, `q[46]` of `flow3.h`): it is built with every sheet its own; each
sheet is told by where its root stands from the body's middle, ahead or behind and to either side; its pitch is held by widening what
stands ahead and narrowing what stands behind, by the same rule and gains as a shifted flap (read of the machine, held: a hold 24.6
times the scatter of its beats), its roll as any whole machine's.  The rotor start turns about its axis as it flies and is left out.

At 12 cells the jellyfish start, let go about every axis, stays aloft through all four flights (it never did fly free before), its up
at most 0.25 rad off.  Sent ahead it gains speed **the other way**, at 0.49 g; sent to a side, the other side, at 0.50 g; whatever it
is told it drifts 0.007 g.  So it answers, hard and the same both ways, with the wrong sign.  What I think happens (not shown: taking
it away has not been tried, rule 13): to lean ahead the rule widens the sheets behind and narrows those ahead, and a wider sheet
pushes the machine away from itself more than the lean it makes brings the lift round, within five beats.

The rule's sign is the rule's, not the machine's: one that leant the other way to go ahead would go where it is sent.  It reads as
it stands (`steer` and `side` below nought count the least); whether which way a machine leans to go somewhere should be read of the
machine held, or be the genome's, is asked of the user.  In water it is not yet swum whole.

### Which way it leans, read of the machine (2026-12-30, the user's decision)

`trial3.flown`: the pairs are flown as the rule has it; a machine that holds its pitch by its fore and aft told apart and went against
every way it was sent has the sign of the lean it wants turned round (``leans`` -1, what it read before under ``against``), and all is
flown once more from the one state.  Not from the machine held, as was proposed: how hard a machine rights itself, which is what
keeps the telling on while it leans, cannot be read of it held.  It costs such a machine its flights twice.

The jellyfish start at 12 cells: against, -0.490 and -0.497 g; with the sign turned, **+0.453 g ahead and +0.456 g to the side**, aloft
through all four flights, its up at most 0.21 rad off, drifting 0.009 and 0.025 g whatever it is told.  It heads off by 0.53 rad, which
nothing holds.

## 2027-01-02: what the sheets' solver leaves over parts a whole machine from its own image

The flying fish built whole, no fluid, a contact reaching 10 cells, a quarter period (73 steps; `tests/test_turn3.py`, the mirror that
pushes as what stands behind it). How far its two wings stand from each other's image, cells, against the tolerance the sheets' steps
are solved to (1e-4 relative in a trial; the cap of 150 steps was not what ended them: ten times the cap changes nothing):

| tolerance | at the end | greatest on the way |
|---|---|---|
| ten times | 2.4e-4 | 5.1e-4 |
| a trial's | 3.9e-5 | 7.8e-5 |
| a tenth | 8.2e-5 | 9.1e-5 |
| a hundredth | 1.0e-5 | 1.0e-5 |
| a thousandth | 5.7e-6 | 5.7e-6 |

It does not grow with the steps (7.8e-5 after 9 of them, 3.9e-5 after 73), so it is not a small difference blown up but what each
solve leaves; under a hundredth the state's single precision is the floor. On the hosted runner the same check read 1.4e-3 at a
trial's tolerance, twenty to forty times this machine's: why so much more there is not known (that machine cannot be had here). The
check solves a hundred times closer since, for it holds the contact's law and not the solver. What follows for the search and is not
mended: a machine built whole and free to turn carries a left-right difference of this size from its solver alone.
