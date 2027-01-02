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

## Not mended: how the stroke plane stands to gravity

Every start is turned about y by its `frame` so that its first sheet lies level, and gravity is the box's z. So every start beats straight
up and down in the box, whatever its source's stroke plane: the hawkmoth, whose plane stands 18 degrees from the level when it hovers, is
flown turned by 72; the bat by 60, the beetle by 65, the dragonfly by 38. What such an animal's wings make to hold it up is then read as
pull along x, and its lift along z is what is left over. No reason for the turn is written down anywhere (it came with the first 3D
solver, 2026-12-23). To stand each start as its source has it is `frame=0` and a body that does not lean; it changes what every reading
of these starts means, and is the user's to decide.

## Not looked at today

The alcid's outline, camber and thickness (the NASA memorandum was not opened), the stiffness distributions of the hawkmoth and the
dragonfly, the DelFly's 44 degrees, the manta's amplitude; and no measured frequency reaches the solver (every start is brought to one
wing length and one tip speed).
