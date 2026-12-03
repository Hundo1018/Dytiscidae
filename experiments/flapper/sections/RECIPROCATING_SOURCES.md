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
