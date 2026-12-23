2026-12-21 15:46, Modal A10 × 8. Meant to be the staged scoring (commit d6c0fd3); seven of the eight sandboxes ran the
previous `f2d.py` (their volume mount did not yet show the upload made 40 s earlier), so `kg_1..4`, `rand_1..3` are a
second run of `f2d_e`'s code and only `rand_4` is the staged version (1.37 simulations per design, 4.4 s per design
against 8.4). Kept as what it is: a repeat of `f2d_e` with the same seeds. Kriging's best per seed, first run and
this one: 0.400 / 0.307, 0.067 / 0.400, 0.400 / 0.400, 0.386 / 0.400 — the same seed gives a different search, because
sums on the GPU are not ordered and the flow is chaotic.
