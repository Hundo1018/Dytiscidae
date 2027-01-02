# The starts held against their sources, 2027-01-02

What each start's wing is told to do, worked out from its drive alone (`python experiments/field/seen3.py`: a stiff wing on its hinge, no
solver), beside what its source gives. Angles in degrees, at 60 % of the span.

| start, sheet | chord to its path, down / up | its source | stroke plane from the level, in the box | its source |
|---|---|---|---|---|
| alcid | 65.3 / 70.9 | | 89.2 | 79 |
| hawkmoth | 43.2 / 46.6 | | 89.3 | 18 |
| dragonfly, fore | 51.7 / 7.6 | 52 / 8 | 89.2 | 52 |
| dragonfly, hind | 52.0 / 12.3 | 52 / 8 | 89.8 | 52 |
| butterfly | 57.0 / 65.0 | | 88.8 | 78.5 |
| delfly | 90 / 90 | | 89.9 | 90 |
| bat | 50.1 / 60.9 | | 85.4 | 30 |
| beetle, flight wing | 42.6 / 52.2 | | 86.1 | 25 |
| flyingfish | 67.7 / 75.0 | | 84.9 | 90 |
| rotor | 70.5 / 32.2 | 70 / 30 | 90.0 | 90 |

## Mended today

- **Dragonfly.** Feather 42 either way and no pitch stood the chord 46 to 52 degrees to its path both ways; now 65 either way about 29.
- **Manta.** Its wave (Fish et al.: the tip 2.23 radians behind the root) stood in the table and nothing was told of it; now the three
  groups of muscles along the span beat each later by its place (7.7, 57.5 and 102.2 degrees). What the fin's own bending makes of that is
  not a wave of exactly that length, and has not been read in the water.
- **Three rows of the page of sources** (`STARTS3D.md`), by what the full texts were read to say on 2026-12-30 and not read again today:
  the rotor's Reynolds number for this case (about 1,600) and what its 1.10 is; the manta's wave number (by the span); the beetle's
  recovery (peak thrust 3 and 8 times peak drag, not a fortieth).
- **A start is one entry** (`starts3d.STARTS`: shells, drive, measured, table). The drives set in the flow are stored with a hash of the
  drive they were set for and are not used when it has changed: the rotor, the dragonfly and the manta go by their tables until
  `trial3.py strokes` is run for them again (no fluid at 24 cells, by their tables: the dragonfly sweeps 81 for 69, the manta 34 for 66,
  the rotor 80 for 70). Their readings are not comparable with earlier ones.

## How the stroke plane stands to gravity: as the sources have it (2027-01-02, the user's decision)

Until today every start was turned about y by a `frame` that laid its first sheet level, and gravity is the box's z: each beat straight
up and down whatever its source's stroke plane (the first table above), the hawkmoth turned by 72 degrees, the bat by 60, the beetle by
65, the dragonfly by 38. No reason for the turn was written down anywhere. It is gone: a start stands with its body along x, level.

That alone did not bring the planes to their sources (the hawkmoth's stood 32.9 degrees from the level, for 18): a sheet flapped about
a line squared to the way its axis runs over its first rows, and near a root the axis runs back as the chord widens, so the hawkmoth's
wing flapped about a line 27 degrees out of its body's plane of symmetry, the bat's 21, the beetle's 20, the rotor's 13. A sheet now
flaps about its chord where its held rows end, and leads about the line from root to tip squared to that (`machine3.Sheet.hinge`).

| start, sheet | chord to its path, down / up | its source | stroke plane from the level, in the box | its source |
|---|---|---|---|---|
| alcid | 65.4 / 70.8 | | 82.8 | 79 |
| hawkmoth | 45.5 / 46.7 | | 15.4 | 18 |
| dragonfly, fore | 49.4 / 7.5 | 52 / 8 | 52.8 | 52 |
| dragonfly, hind | 55.7 / 12.3 | 52 / 8 | 52.8 | 52 |
| butterfly | 56.6 / 65.9 | | 80.1 | 78.5 |
| delfly | 90 / 90 | | 90.0 | 90 |
| bat | 49.7 / 61.4 | | 26.0 | 30 |
| beetle, flight wing | 46.6 / 50.1 | | 22.3 | 25 |
| flyingfish | 76.5 / 76.6 | | 79.0 | 90 (assumed) |
| rotor | 71.8 / 34.2 | 70 / 30 | 90.0 | 90 |

What is left between a plane and its source (up to 4 degrees) is the twist the sheet is built with at its root. The dragonfly's feather
and pitch were set again for the new line (67 about 24). The rotor's mount is level and its body upright (it leant 20 degrees).

What follows from it. Every start's drives set in the flow were set for the old line and the old attitude, and none is used (`design3.of`
now takes in the code that moves a sheet, beside the table): all eleven go by their tables until `trial3.py strokes` is run again, and
with no fluid they overshoot (alcid 110 degrees for 88, hawkmoth 136 for 115, bat 135 for 110; the manta 34 for 66). No reading of any
start is comparable with one of before. The body lies level for every start, which for an animal that hovers with its body up (a
hawkmoth at some 40 degrees) is not its attitude: the sources' tables here give stroke planes, not body angles. Five bars of
`tests/test_turn3.py` that were numbers of the hawkmoth beating straight up and down are restated, each with what it was and what is read.

## Not looked at today

The alcid's outline, camber and thickness (the NASA memorandum was not opened), the stiffness distributions of the hawkmoth and the
dragonfly, the DelFly's 44 degrees, the manta's amplitude; and no measured frequency reaches the solver (every start is brought to one
wing length and one tip speed).

## 2027-01-02, evening: the drives set again, rehearsed on the processor at 12 cells

`python experiments/field/trial3.py strokes OUT.json cells=12` (all eleven, five rounds, 2.6 beats each, gain 0.7; code fb9689c; 2,332 s on
one core; no bar was written before it: it was run to time the driver and to see whether it ends). What the tip sweeps and how far the
chord leads in air after the last round, against the table (degrees):

| start | sweep, got of wanted | lead, got of wanted | middle, got of wanted |
|---|---|---|---|
| alcid | 88.0 of 88 | 22.0 of 22 | +5.0 of +5 |
| hawkmoth | 115.0 of 115 | 48.1 of 48 | 0.0 of 0 |
| dragonfly (fore, hind) | 69.1, 69.0 of 69 | 67.2, 67.1 of 67 | 0.0 of 0 |
| bat | 110.0 of 110 | 35.0 of 35 | +5.0 of +5 |
| flyingfish | 30.0 of 30 | 20.0 of 20 | +8.0 of +8 |
| manta | 60.0 of 66 | 21.4 of 30 | -0.3 of 0 |
| butterfly | 104.6 of 120 | 28.6 of 30 | +19.5 of +25 |
| rotor | 87.7 of 70 | 33.7 of 40 | +3.6 of 0 |
| beetle (hind wing) | 159.4 of 130 | 62.4 of 45 | +8.1 of 0 |
| delfly | 21.8 of 44 | 7.4 of 0 | +19.6 of +9 |
| jellyfish (two sheets) | 30.5, 72.8 of 50 | none | +10.7, -4.3 of 0 |

Five starts come to their tables and the manta nearly; five do not after five rounds. Why is not known (one grid, one run): the wings of
the butterfly and the delfly meet, which a drive at the root cannot undo; for the rotor, the beetle and the jellyfish nothing has been
tried. Not to be paid for on a card before it is known whether the rule ends for them at all; the stored drives stay unused, and all
eleven go by their tables.
