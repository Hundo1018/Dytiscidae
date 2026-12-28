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

## Which cannot be built whole

`jellyfish` and `rotor` (kind `half-turn`): their images stand round an axis, so there is no left and right side. The delfly has a second mirror
(`mirror-z`); it is unfolded there first (`design3.unfold`, as `trial` flies it) and then built whole, four sheets.

## Not done

No free roll or yaw; no water; one grid; no run on a card (the kernel's text changed, so `known3` has to be passed again before a paid run);
shifts read for longer than eight beats.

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
