# Reciprocating (flapping) wing force: what measurements exist at Re 1e4-1e5

2026-12-03. Search for PX (`PREREG_PX_cfd.md`, last section): the strip solver matches the revolving wing at Re 5e4
(Q2, pigeon wing) but gives 1/0.63 of the outside solver's hover lift on a reciprocating stroke. Measured reciprocating
data were looked for to repair from; the outside solver stays the test.

Method: abstracts and open text read on the web by a search agent; no PDF or data file downloaded; nothing below has
been read in full here. Every paper normalises CL differently (maximum tip speed, speed at r2, mean tip speed): no
number below is comparable with the 0.63 until re-normalised to the strip solver's reference.

**Result: no measured reciprocating force at chord Re ~1e5 with a flip on an AR ~2 wing was found.** Highest measured
reciprocating Re found: about 2.5e4. No same-wing revolving-against-reciprocating comparison at Re >= 1e4 was found.

| rank | source | Re | what | numbers available | read on the page |
|---|---|---|---|---|---|
| 1 | Benedict, Coleman, Mayo, Chopra 2016, AIAA J 54(4):1145, doi:10.2514/1.J052947 (conf. 10.2514/6.2013-1706) | ~2.5e4 (mean chord, max tip speed) | rigid flapping-pitching wing in air, root 6-axis balance, vacuum run subtracted, time-resolved | paywalled | lift rises as the LEV grows, then falls progressively as it convects |
| 2 | Tian, Marquez Gonzalez, Bocanegra Evans, Balakumar, Shu 2015, Int J Micro Air Veh 7(3):347, doi:10.1260/1756-8293.7.3.347 | 850-13,000 | up-scaled robotic hummingbird, rigid 2-DOF wings, lift/drag histories + DPIV | open access, figures only | mean CL falls below Re ~6,000; above it the Re effect "indiscernible"; LEV attached most of the stroke, shed at each half-stroke start |
| 3 | Jones & Babinsky 2011, Exp Fluids 51:197, doi:10.1007/s00348-010-1037-3 | 1e4-6e4 | single waving stroke from rest (no reversal, no flip), AR 2 and 4, 5-45 deg, balance + PIV | not established | transient peak ~1.5x quasi-steady in the first chord of travel, then LEV separates, lift drops and recovers to an intermediate value |
| 4 | Phillips & Knowles 2011, Proc IMechE G 225:723, doi:10.1177/0954410011401705 | ~1e4 | 3-DOF flapper in air, ~150 mm span, cycle-mean lift | figures only | mean lift ~ f^1.5; best at mid-stroke 45 deg and pitch reversal advanced up to 5 % of the period |
| 5 | Kwon & Chang 2025, Sci Rep, doi:10.1038/s41598-025-86113-9 (PMC11825878) | ~1.0e4 | robotic wings in water, hummingbird kinematics (rigid), 0.25 Hz, AR ~3-4; CL on 1/2 rho U_tip^2 S r2^2, U_tip = 2 phi R f | open access; mean CL in Supplementary Table S1 (not opened) | |

Lower: Gehrke & Mulleners 2021, Bioinspir Biomim 16:026016 (arXiv 2007.15729): Re 4,895, water, rigid plate R/c ~3.1,
180 deg stroke, k 0.19, stroke-mean CL 1.20-2.09 over optimised pitch profiles (CL on 2 phi f R at r2); force traces
and PIV, just under the Re range. Broadley et al. 2022 (doi:10.2514/6.2022-0307): revolving only, Re 5e3-1.5e4,
lift slope falls with Re and radial centroid.

Not located or not checked: Han & Chang (KAIST hawkmoth model), Lua/Lim (NUS) at Re ~1e4, Lentink & Dickinson 2009
(wrong article fetched), Percin, Usherwood & Ellington 2002. Bayiz & Cheng Dryad set (doi:10.5061/dryad.zgmsbccbs):
548 robotic-wing trajectories, Re not stated.

What the abstracts suggest (inference, not measured here): rows 1 and 3 describe a leading-edge vortex that grows,
separates and leaves lift lower for the rest of the stroke at Re 1e4-6e4, which is the shape of the outside solver's
mid-stroke deficit and is what the strip solver's LEV model (full strength through each half-stroke at low Rossby
number) does not do. Row 2 says mean lift does not fall with Re above ~6e3 under reciprocation, up to 1.3e4.

## 2026-12-03, later: two open files downloaded (with the user's permission) and read

Files in `sections/reciprocating/raw/` (gitignored, untrusted, not executed; text extracted with `python3 -I` / `pdftotext`):
`kwon2025_supp.docx` (1.7 MB, Supplementary Information), `kwon2025_article.html` (0.4 MB, the article page),
`gehrke2021_arxiv.pdf` (9.1 MB, arXiv 2007.15729).

**Kwon & Chang 2025, Table S1** (water tank, 3-DOF robot, ensemble of ~50 cycles after the first 3-4, wake developed;
CL on 1/2 rho U_tip^2 S r2^2 with U_tip = 2 phi R f; uncertainty at most 3.12 %). Rows with the rigid hummingbird wing
(EI_non 2,704-22,696) and the other two wings:

| motion | Re | CL bumblebee wing | CL hawkmoth wing | CL hummingbird wing | CD (hummingbird wing) |
|---|---|---|---|---|---|
| bumblebee | ~2,760 | 1.7099 | 1.7277 | 1.6295 | 1.2148 |
| hawkmoth | ~5,100 | 2.0183 | 2.0251 | 1.7065 | 1.7276 |
| hummingbird | ~10,130 | 1.6873 | 1.7172 | 1.6263 | 1.2006 |

Kinematics are third-order Fourier fits shown as figures only (article Fig. 2b, Supplementary Fig. S1); not tabulated.

**Gehrke & Mulleners 2021** (water, rigid rectangle c 34 mm, R 107 mm plus a root cut-out R0, sinusoidal stroke of
180 deg peak to peak, 0.25 Hz, k 0.19, Re 4,895; CL on 1/2 rho R c U^2 with U = 2 phi f R2, the stroke-average speed at
R2). The pitch profiles are a parametrised family optimised by a genetic algorithm; reproducing one needs its
parameters and R0, not yet extracted.

**A rough cross-check, not a result.** For a sinusoidal stroke the mean of the squared speed is pi^2/8 = 1.234 times
the square of the mean speed, so a coefficient on the mean speed is 1.234 times one on the mean dynamic pressure.
Kwon's hummingbird row (1.626 at Re 1e4, wake developed) is then about 1.32 on a mean-dynamic-pressure basis. On that
basis the PX hover reads 2.34 in the strip solver and 1.47 in the outside solver (`PREREG_PX_cfd.md`: 7.403 N and
4.647 N on 3.16 N of q S per wing). Different wing (AR, planform, flexibility), different kinematics (incidence
history, deviation, an unknown non-sinusoidal stroke): it does not test the strip solver. It says only that a
measured reciprocating wing at Re 1e4 sits near the outside solver's figure, not near the strip solver's. The test is
the strip solver run on a measured case's own geometry and kinematics.
