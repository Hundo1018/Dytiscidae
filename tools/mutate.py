#!/usr/bin/env python3
"""Break the code on purpose and find out which tests notice.

Why
---

A test suite's own output cannot tell you whether it is effective.  Nineteen
files, 13,308 lines and every suite green is compatible with a suite that would
stay green through a sign error in the policy loss.  The only measurement that
separates the two is to introduce the sign error and look.

So each entry below is a *defect this project could plausibly ship*: a dropped
recursion in GAE, a clip that does not clip, an optimiser step that never runs,
a reverted fix.  The harness applies one at a time to a throwaway copy of the
tree, runs the suites that ought to catch it, and reports `caught` or
`SURVIVED`.  A survivor is not a bug in the code -- the code is fine once the
mutation is reverted -- it is a **hole in the tests**, named precisely enough to
close.

What it deliberately does not do
--------------------------------

It does not mutate at random.  Random operator mutation (`+` to `-`, `<` to
`<=`) generates mostly equivalent or absurd variants and buries the signal in
triage.  Every mutation here is hand-written to model a real failure mode, and
carries the suites that *should* see it, so "caught by nothing" and "caught by
the wrong suite" are different results.

It never touches the working tree.  The tree is copied with `git ls-files`, so
uncommitted edits to tracked files are included and nothing that is not tracked
is.  A mutation that does not apply exactly once is reported as `MISAPPLIED`
rather than silently skipped -- a mutation harness whose mutations quietly fail
to apply reports a perfect score.

Usage
-----

    PYTHONPATH=. .venv/bin/python tools/mutate.py            # every mutation
    PYTHONPATH=. .venv/bin/python tools/mutate.py --only gae # by id substring
    PYTHONPATH=. .venv/bin/python tools/mutate.py --list
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = str(ROOT / ".venv" / "bin" / "python")
if not Path(PYTHON).exists():                                # pragma: no cover
    PYTHON = sys.executable


@dataclass(frozen=True)
class Mutation:
    """One deliberate defect, and who ought to notice it."""

    id: str
    path: str
    find: str
    replace: str
    #: What the mutation models, in the terms a reviewer would use.
    defect: str
    #: Suites that should fail.  The first that fails ends the run for this
    #: mutation, so put the cheapest one first.
    suites: tuple
    #: Which checklist item this is evidence for.
    item: str = ""


@dataclass
class Result:
    mutation: Mutation
    status: str                 # "caught" | "SURVIVED" | "MISAPPLIED" | "ERROR"
    by: str = ""                # the suite that caught it
    detail: str = ""
    seconds: float = 0.0
    failing_checks: list = field(default_factory=list)


# --------------------------------------------------------------------------
# The mutations.  Grouped by what they model.
# --------------------------------------------------------------------------

MUTATIONS: tuple = (
    Mutation(
        id='cross3-the-cards-compiler-is-given-cross3-under-flow3s-name',
        path='experiments/field/cross3_cuda.py',
        find='    program = "cross3.h"',
        replace='    program = "flow3.h"',
        defect="the card's compiler is given cross3.h under the name flow3.h: where cross3.h takes in flow3.h the compiler takes that for cross3.h itself and reads nothing, and no kernel of the box with a surface compiles (the first paid run, 2026-12-24)",
        suites=('test_cross3::test_the_cards_compiler_takes_the_kernels',), item="sea crossing"),
    Mutation(
        id='trial3-the-burst-is-held-against-the-lesser-of-hovering-and-swimming',
        path='experiments/field/trial3.py',
        find='hard = [max(a / d3.rate(designs[i], "air"), w / d3.rate(designs[i], "water")) or None',
        replace='hard = [min(a / d3.rate(designs[i], "air"), w / d3.rate(designs[i], "water")) or None',
        defect="the ceiling on what a machine's muscles do at the surface is set by the easier of its steady works, held in air or in water: it stands lower than was meant, and what the muscles did is told as a greater multiple of their steady work than it was",
        suites=('test_cross3::test_the_trials_part_at_the_surface_reads_the_burst_and_keeps_what_a_film_needs',), item="3D search"),
    Mutation(
        id='cross3-how-wet-the-sheets-are-is-reckoned-in-32-bits-on-a-card',
        path='experiments/field/cross3.py',
        find='w = (self.wet * self.one).reshape(self.D, self.K, 2).sum(1)',
        replace='w = (self.wet * 1.0).reshape(self.D, self.K, 2).sum(1)',
        defect="how wet a machine's sheets are is a 64-bit number on the processor and a 32-bit one on a card: after some hundred steps the two runs differ in the kind of nodes at the surface, and the card is held against the processor for something no kernel did",
        suites=('test_cross3::test_the_boxs_own_arithmetic_runs_on_arrays_as_the_card_holds_them',), item="sea crossing"),
    Mutation(
        id='trial3-a-machine-that-turns-is-run-at-the-surface-without-its-turn',
        path='experiments/field/trial3.py',
        find='        if getattr(D, "turn", 0.0):',
        replace='        if False:',
        defect="the rotor is run in the box with a surface, which does not turn it: what is read there is another machine's way out of the water, filed under the rotor's name",
        suites=('test_evolve3::test_designs_that_have_been_to_the_waters_surface_are_ranked_with_the_sixth_number',), item="3D search"),
    Mutation(
        id='evolve3-a-still-machine-may-rise',
        path='experiments/field/evolve3.py',
        find='q["height"] <= 0.02 and q["z_end"] - q["z_start"] < 0.02 for q in r["still"]',
        replace='q["height"] <= 0.02 for q in r["still"]',
        defect='a machine that holds its drives still and whose body rises in the water passes the first bar of the surface so long as its number reads nothing: the bar no longer looks at what the body did',
        suites=('test_evolve3::test_the_bars_of_the_surface_say_no_when_they_should',), item='3D search'),
    Mutation(
        id='evolve3-seven-designs-on-two-grids-will-do',
        path='experiments/field/evolve3.py',
        find='r["s2"] = bool(len(both) >= 8 and r["rank"] >= 0.7 and r["same_side"] >= 0.8)',
        replace='r["s2"] = bool(len(both) >= 3 and r["rank"] >= 0.7 and r["same_side"] >= 0.8)',
        defect='the coarse grid is passed for the search on fewer designs than the bar was written for: one that a grid could not measure is left out and the rest are taken for all',
        suites=('test_evolve3::test_the_bars_of_the_surface_say_no_when_they_should',), item='3D search'),
    Mutation(
        id='evolve3-a-grid-that-was-not-run-passes-the-second-bar',
        path='experiments/field/evolve3.py',
        find='r["s2"] = bool(len(both) >= 8 and r["rank"] >= 0.7 and r["same_side"] >= 0.8) if fine else None',
        replace='r["s2"] = bool(len(both) >= 8 and r["rank"] >= 0.7 and r["same_side"] >= 0.8) if fine else True',
        defect="the coarse grid is passed for the search without the finer grid having been run: not measured reads as passed",
        suites=('test_evolve3::test_the_bars_of_the_surface_say_no_when_they_should',), item='3D search'),
    Mutation(
        id='evolve3-a-ceiling-that-does-not-hold-passes',
        path='experiments/field/evolve3.py',
        find='all(v is not None and v <= c3.BURST for v in b6)',
        replace='all(v is None or v <= 10.0 * c3.BURST for v in b6)',
        defect="the sixth bar of the surface is passed by a run that counted though its muscles had done more over a beat than they can, or whose work could not be read",
        suites=('test_evolve3::test_the_bars_of_the_surface_say_no_when_they_should',), item='3D search'),
    Mutation(
        id='cross3-the-most-over-a-beat-is-the-mean-of-the-run',
        path='experiments/field/cross3.py',
        find='watt_beat=float(_over(watt, t[1:], Ta).max()) if len(watt) else 0.0',
        replace='watt_beat=float(watt.mean()) if len(watt) else 0.0',
        defect="what a machine's muscles spend at their most over one beat is read as their mean over the whole run: a burst of a beat as it comes through the surface is lost among the seconds under water",
        suites=('test_cross3::test_what_counts_as_out_of_the_water_and_as_in_it',), item='sea crossing'),
    Mutation(
        id='cross3-power-in-air-is-read-while-the-sheets-are-wet',
        path='experiments/field/cross3.py',
        find='dry = (s[1:] <= 0.01) & (wet[1:] <= 0.01) & (last[1:] if way == "out" else True)',
        replace='dry = (s[1:] <= 0.01) & (last[1:] if way == "out" else True)',
        defect="what a machine's muscles spend in air is read from the moment its drives are at their air set, its sheets still in the water: the grid's reading of flying is mixed with beating in water",
        suites=('test_cross3::test_what_counts_as_out_of_the_water_and_as_in_it',), item='sea crossing'),
    Mutation(
        id='flow3-a-step-is-a-whole-unit-of-the-drives-clock-in-the-sea-too',
        path='experiments/field/flow3.h',
        find='    const float tick = far[7];',
        replace='    const float tick = 1.0f + 0.0f * far[7];',
        defect="where the drives' clock goes a fraction of a unit a step (a machine in water in cross3), their work is reckoned as if it went a whole unit: 27 times what they spend",
        suites=('test_cross3::test_a_slow_clock_is_a_slow_beat',), item="sea crossing"),
    Mutation(
        id='cross3-the-gate-never-stops-a-machine',
        path='experiments/field/cross3.py',
        find='hit = np.flatnonzero(over > BURST * hard)',
        replace='hit = np.flatnonzero(over > 1e9 * BURST * hard)',
        defect="no machine is stopped where its muscles would have to do more than they can: one whose drives change while its wings are wet beats in water near its rate in air and counts for being thrown out of it (four of the first ten designs on a card, 2026-12-24)",
        suites=('test_cross3::test_a_machine_counts_as_far_as_its_muscles_can_take_it',), item="sea crossing"),
    Mutation(
        id='cross3-what-the-drives-coming-on-took-is-counted-against-the-machine',
        path='experiments/field/cross3.py',
        find='return let, np.where(np.arange(len(L)) >= let, all_ - all_[let], 0.0), float(all_[let]), _clock(L, u)',
        replace='return let, all_, float(all_[let]), _clock(L, u)',
        defect="what a machine's muscles did while it was held and its drives came on is counted as part of its way out: one whose posture takes work to take up is stopped before it has moved",
        suites=('test_cross3::test_a_machine_counts_as_far_as_its_muscles_can_take_it',), item="sea crossing"),
    Mutation(
        id='cross3-a-machine-counts-the-look-at-which-its-muscles-did-too-much',
        path='experiments/field/cross3.py',
        find='why[d], end[d] = GATED, max(g - 1, 0)',
        replace='why[d], end[d] = GATED, g',
        defect="a machine stopped by its muscles counts up to the look at which they had done too much, not the one before: what it gained in that look, by more than they can do, is in its number",
        suites=('test_cross3::test_a_machine_counts_as_far_as_its_muscles_can_take_it',), item="sea crossing"),
    Mutation(
        id='cross3-a-machine-on-its-way-out-is-let-go-at-its-first-look',
        path='experiments/field/cross3.py',
        find='if self.let[d] is None and q["clock"] >= self.U[d]["ramp"] * self.T[d]:',
        replace='if self.let[d] is None:',
        defect="a machine on its way out is let go while its drives are still coming on: their coming on pushes it up by itself (a fifth of a wing length for two of the first ten designs on a card), and what it takes is counted against its muscles",
        suites=('test_cross3::test_a_machine_counts_as_far_as_its_muscles_can_take_it',), item="sea crossing"),
    Mutation(
        id='cross3-the-most-over-a-beat-of-the-clock-is-what-the-last-beat-took',
        path='experiments/field/cross3.py',
        find='work_beat=float(over.max())',
        replace='work_beat=float(over[-1])',
        defect="the most a machine's muscles did over one beat of their clock is read as what they did over its last beat: what they did as it came through the surface is not held against their ceiling",
        suites=('test_cross3::test_what_counts_as_out_of_the_water_and_as_in_it',), item="sea crossing"),
    Mutation(
        id='cross3-a-machine-stopped-by-its-muscles-counts-past-leaving',
        path='experiments/field/cross3.py',
        find='if q["w_end"] < 0.0 or why[d] == GATED else float(x)',
        replace='if q["w_end"] < 0.0 else float(x)',
        defect="a machine that is clear of the water when its muscles would have to do more than they can counts for more than leaving it: being thrown out pays as flying out does",
        suites=('test_cross3::test_a_machine_counts_as_far_as_its_muscles_can_take_it',), item="sea crossing"),
    Mutation(
        id='trial3-a-design-that-cannot-carry-its-weight-goes-to-the-surface',
        path='experiments/field/trial3.py',
        find='return q.get("lift_weight") is not None and q["lift_weight"] >= 1.0',
        replace='return q.get("lift_weight") is not None and q["lift_weight"] >= 0.0',
        defect="designs that do not lift their own weight in air are taken to the water's surface, at ten times the price of the rest of their trial, to be told that they do not leave it",
        suites=('test_evolve3::test_designs_that_have_been_to_the_waters_surface_are_ranked_with_the_sixth_number',), item="3D search"),
    Mutation(
        id='evolve3-the-models-of-the-five-numbers-look-at-the-surfaces-numbers',
        path='experiments/field/evolve3.py',
        find='if not b.startswith(("water" if c < 2 else "air", "surface", "steer"))] for c in range(5)]',
        replace='if not b.startswith("water" if c < 2 else "air")] for c in range(5)]',
        defect="the models of lift, speed and the rest take the numbers that only say how the drives change at the water's surface for causes of what happens in air and in water",
        suites=('test_evolve3::test_the_models_slope_and_what_it_may_look_at',), item="3D search"),
    Mutation(
        id='evolve3-a-design-that-has-not-been-to-the-surface-ranks-as-one-that-left-the-water',
        path='experiments/field/evolve3.py',
        find='NOT_YET = worth3.counts("leave", 0.0)',
        replace='NOT_YET = 1.0',
        defect="a design that was never taken to the water's surface is ranked as if it had left the water fully: not being measured is the best that can happen to a design",
        suites=('test_evolve3::test_designs_that_have_been_to_the_waters_surface_are_ranked_with_the_sixth_number',), item="3D search"),
    Mutation(
        id='trial3-the-way-out-of-the-water-is-not-in-the-worth-of-six',
        path='experiments/field/worth3.py',
        find='    x = [counts(k, q.get(k)) for k in SIX]',
        replace='    x = [counts(k, q.get(k)) for k in FIVE]',
        defect='the worth that designs taken to the surface are ranked by leaves the sixth number out: every design has it, and none is any better for leaving the water',
        suites=('test_evolve3::test_designs_that_have_been_to_the_waters_surface_are_ranked_with_the_sixth_number',), item="3D search"),
    Mutation(
        id='evolve3-a-start-goes-on-ranking-by-the-worth-of-five',
        path='experiments/field/evolve3.py',
        find='f = [ranked(q) if q.get("worth") is not None else 0.0 for q in self.Q] if self.ashore() else [q.get("worth") or 0.0 for q in self.Q]',
        replace='f = [q.get("worth") or 0.0 for q in self.Q]',
        defect='the designs a start breeds from are its best by the five numbers whatever they did at the surface: what is learned there selects nothing',
        suites=('test_evolve3::test_designs_that_have_been_to_the_waters_surface_are_ranked_with_the_sixth_number',), item="3D search"),
    Mutation(
        id='trial3-every-design-with-a-worth-goes-to-the-surface',
        path='experiments/field/trial3.py',
        find='key=lambda i: -worths[i])[:beach])',
        replace='key=lambda i: -worths[i])[:])',
        defect='the limit on how many designs of a start are taken to the surface in a round does nothing: a round costs several times what was reckoned',
        suites=('test_evolve3::test_the_search_learns_the_numbers_of_the_surface',), item="3D search"),
    Mutation(
        id='trial3-a-design-below-its-starts-bar-goes-to-the-surface',
        path='experiments/field/trial3.py',
        find='(shore is None or shore[i] is None or w >= shore[i])]',
        replace='(shore is None or shore[i] is None or w >= 0.0)]',
        defect='a design whose worth is below what its start has hope for is taken to the surface all the same',
        suites=('test_evolve3::test_the_search_learns_the_numbers_of_the_surface',), item="3D search"),
    Mutation(
        id='cross3-a-leap-counts-for-more-than-being-clear',
        path='experiments/field/cross3.py',
        find='q["leave"] = (float(min(x, 1.0)) if q["w_end"] < 0.0 or why[d] == GATED else float(x)) if q["fine"] else None',
        replace='q["leave"] = float(x) if q["fine"] else None',
        defect='the number a way out is judged by goes on growing for a machine that is clear of the water but falling: the higher it leapt, the more it counts',
        suites=('test_cross3::test_what_counts_as_out_of_the_water_and_as_in_it',), item="sea crossing"),
    Mutation(
        id='cross3-a-way-out-is-read-at-its-last-look',
        path='experiments/field/cross3.py',
        find='first, low = L[0]["lowest"] / R, min(v["lowest"] for v, on in zip(L, last) if on) / R',
        replace='first, low = L[0]["lowest"] / R, L[-1]["lowest"] / R',
        defect="a way out is read where the machine's lowest point is at the run's end, not where it was lowest in its last two beats: one that bobs through the surface is read at the top of its bob",
        suites=('test_cross3::test_what_counts_as_out_of_the_water_and_as_in_it',), item="sea crossing"),
    Mutation(
        id='cross3-a-way-out-not-measured-reads-as-none-made',
        path='experiments/field/cross3.py',
        find='q["leave"] = (float(min(x, 1.0)) if q["w_end"] < 0.0 or why[d] == GATED else float(x)) if q["fine"] else None',
        replace='q["leave"] = (float(min(x, 1.0)) if q["w_end"] < 0.0 or why[d] == GATED else float(x)) if q["fine"] else 0.0',
        defect='a run whose numbers were not finite gets 0 for its way out, the value of a machine that was measured and did nothing',
        suites=('test_cross3::test_what_counts_as_out_of_the_water_and_as_in_it',), item="sea crossing"),
    Mutation(
        id='cross3-every-machine-changes-its-drives-by-the-same-rule',
        path='experiments/field/cross3.py',
        find='self.s += (((w - self.lo) / self.wide).clip(0.0, 1.0) - self.s) * self.alpha',
        replace='self.s += (w - self.s) * self.alpha',
        defect="where and how sharply a machine's drives change with its wetness is not its own: the numbers the search sets for it do nothing",
        suites=('test_cross3::test_the_drives_stand_between_their_two_sets_by_how_wet_the_sheets_are',), item="sea crossing"),
    Mutation(
        id='cross3-every-machines-drives-follow-with-the-same-delay',
        path='experiments/field/cross3.py',
        find='dev(1.0 / (beats[:, 0] * sw[:, 0]), np.float32)',
        replace='dev(1.0 / beats[:, 0], np.float32)',
        defect="the delay with which a machine's drives follow its wetness is a beat in air for all: the number the search sets for it does nothing",
        suites=('test_cross3::test_the_drives_stand_between_their_two_sets_by_how_wet_the_sheets_are',), item="sea crossing"),
    Mutation(
        id='cross3-the-film-is-not-in-the-sheets-mass',
        path='experiments/field/cross3.py',
        find='q.P[m3.MS] = q.P[m3.MS] + add',
        replace='q.P[m3.MS] = q.P[m3.MS] + 0.0 * add',
        defect="the water a wetted wing carries out is counted in the machine's weight but its wings beat as light as dry",
        suites=('test_cross3::test_what_holds_a_machine_back_at_the_surface_is_put_in_at_its_most',), item="sea crossing"),
    Mutation(
        id='cross3-nothing-holds-the-sheets-at-the-surface',
        path='experiments/field/cross3.py',
        find='- self.cling * 4.0 * w * (1.0 - w)',
        replace='- 0.0 * self.cling * 4.0 * w * (1.0 - w)',
        defect="the pull of the water's surface on sheets that stand through it is left out: a way out is as easy as if water had no surface tension",
        suites=('test_cross3::test_what_holds_a_machine_back_at_the_surface_is_put_in_at_its_most',), item="sea crossing"),
    Mutation(
        id='cross3-the-film-weighs-nothing',
        path='experiments/field/cross3.py',
        find='self.base - self.filmg * (1.0 - w)',
        replace='self.base - 0.0 * self.filmg * (1.0 - w)',
        defect='the water a wetted wing carries out has mass but no weight',
        suites=('test_cross3::test_what_holds_a_machine_back_at_the_surface_is_put_in_at_its_most',), item="sea crossing"),
    Mutation(
        id='cross3-a-still-machine-is-run-with-its-drives-on',
        path='experiments/field/cross3.py',
        find='        E.root[m][..., 1:] = 0.0\n        E.act[m][..., 1:] = 0.0',
        replace='        E.root[m][..., 1:] *= 1.0\n        E.act[m][..., 1:] *= 1.0',
        defect='the machine that is to hold its drives still beats like the other: what the number reads for a machine that does nothing is never asked',
        suites=('test_cross3::test_a_machine_that_holds_its_drives_still_does_not_leave_the_water',), item="sea crossing"),
    Mutation(
        id='cross3-a-marker-reads-the-nodes-round-it-unweighed',
        path='experiments/field/flow3.h',
        find='float m = g * mass_at(buf, base + tile, q);',
        replace='float m = g;',
        defect="where water and air stand in one box a marker at the waterline reads the plain mean of the eight nodes round it: half the wind, which it then meets with half the water's weight",
        suites=('test_cross3::test_a_sheet_that_stands_through_the_surface_in_a_wind_is_pushed_by_its_dry_part',), item="sea crossing"),
    Mutation(
        id='cross3-a-marker-gives-each-node-a-nodes-share',
        path='experiments/field/flow3.h',
        find='float im = mass_at(buf, base + tile, q) > 0.0f ? light : 0.0f;',
        replace='float im = mass_at(buf, base + tile, q) > 0.0f ? 1.0f / mass_at(buf, base + tile, q) : 0.0f;',
        defect='what a marker gives is shared among the eight nodes as in a fluid of one density: a node of air beside the waterline takes as much momentum as a node of water and goes eight hundred times as fast',
        suites=('test_cross3::test_what_the_markers_give_is_what_the_water_and_the_air_get',), item="sea crossing"),
    Mutation(
        id='cross3-a-markers-layer-weighs-as-water-wherever-it-stands',
        path='experiments/field/cross3.h',
        find='now[p] = a * w;',
        replace='now[p] = a;',
        defect='the layer of fluid a marker holds is as heavy as water in air too: a wing in air pushes eight hundred times too hard',
        suites=('test_cross3::test_wholly_in_air_or_in_water_the_seas_step_is_the_batchs',), item="sea crossing"),
    Mutation(
        id='cross3-the-air-passes-through-the-water',
        path='experiments/field/cross3.h',
        find='V3 d = e * (uw - ua);',
        replace='V3 d = 0.0f * (uw - ua);',
        defect="the air is not held to the water's velocity where there is water: a wing over the surface feels no floor under it",
        suites=('test_cross3::test_the_air_meets_still_water_as_a_floor',), item="sea crossing"),
    Mutation(
        id='cross3-what-the-markers-gave-does-not-reach-the-water',
        path='experiments/field/cross3.h',
        find='if (kind & 3) { float* w = row(S.src, tile, c);',
        replace='if (0) { float* w = row(S.src, tile, c);',
        defect='what a sheet gives the mixture is handed on to the air alone: the water never learns that a wing moved in it',
        suites=('test_cross3::test_what_the_markers_give_is_what_the_water_and_the_air_get',), item="sea crossing"),
    Mutation(
        id='cross3-what-the-markers-gave-does-not-reach-the-air',
        path='experiments/field/cross3.h',
        find='if (kind != S_BODY && kind != S_WATER) { float* a = row(air, tile, c);',
        replace='if (0) { float* a = row(air, tile, c);',
        defect='what a sheet gives the mixture is handed on to the water alone: in a box with no water a wing moves no air',
        suites=('test_cross3::test_wholly_in_air_or_in_water_the_seas_step_is_the_batchs',), item="sea crossing"),
    Mutation(
        id='cross3-the-water-gives-the-body-nothing-it-keeps',
        path='experiments/field/cross3.h',
        find='keep[6 + c] = q[4 + c] * (f[c] - Kv[c] + cu * vv[c] - grav[c] * sliver);',
        replace='keep[6 + c] = 0.0f;',
        defect='what the water gives a free body in a step is not carried in its momentum: its weight adds up step after step and nothing answers it',
        suites=('test_cross3::test_a_body_that_leans_lies_where_archimedes_has_it',), item="sea crossing"),
    Mutation(
        id='surf3-a-body-that-leans-is-placed-level',
        path='experiments/field/surf3.h',
        find='float x = (B.co * X + B.si * Z) / B.a, y = (dy + (((p >> 2) & 3) + 0.5f) * 0.25f - 0.5f) / B.b, z = (B.co * Z - B.si * X) / B.c;',
        replace='float x = X / B.a, y = (dy + (((p >> 2) & 3) + 0.5f) * 0.25f - 0.5f) / B.b, z = Z / B.c;',
        defect='the cells a leaning body takes in the water are those of the same body level: it displaces another volume at the same depth',
        suites=('test_cross3::test_a_body_that_leans_lies_where_archimedes_has_it',), item="sea crossing"),
    Mutation(
        id='cross3-a-body-in-the-sea-weighs-nothing',
        path='experiments/field/cross3.py',
        find='pull = (0.0, 0.0, -mass * float(self.g[design])) if pull is None else pull',
        replace='pull = (0.0, 0.0, 0.0) if pull is None else pull',
        defect='a machine let go in the sea has mass but no weight: the water lifts it and nothing holds it down',
        suites=('test_cross3::test_a_body_that_leans_lies_where_archimedes_has_it',), item="sea crossing"),
    Mutation(
        id='cross3-under-water-the-drives-beat-as-fast-as-in-air',
        path='experiments/field/cross3.py',
        find='self.rate[...] = 1.0 + self.s * self.slow',
        replace='self.rate[...] = 1.0 + 0.0 * self.s * self.slow',
        defect="the drives' clock does not slow as the sheets get wet: under water a wing is beaten at its rate in air, some twenty-seven times too fast",
        suites=('test_cross3::test_the_drives_stand_between_their_two_sets_by_how_wet_the_sheets_are',), item="sea crossing"),
    Mutation(
        id='cross3-what-keeps-sheets-apart-is-as-stiff-under-water-as-in-air',
        path='experiments/field/cross3.py',
        find='self.Hf[:, self.pcol] = self.push * self.rate[self.of] ** 2',
        replace='self.Hf[:, self.pcol] = self.push',
        defect="what keeps a machine's sheets off one another and off a mirror stays so much a step of the box, though under water the drives' clock goes some twenty-seven times slower: it is seven hundred times as stiff against the wing as in the wing's own trial in water, and the muscles are booked six times the work (alcid, 8 cells, 2026-12-24)",
        suites=('test_cross3::test_the_drives_stand_between_their_two_sets_by_how_wet_the_sheets_are',), item="sea crossing"),
    Mutation(
        id='attitude3-a-design-that-makes-no-force-has-a-hover',
        path='experiments/field/attitude3.py',
        find='    if lift <= 1e-9 * W:\n',
        replace='    if False:\n',
        defect='a design that makes no force is brought to a hover by a beat without end: its numbers are of no machine, and read as measured',
        suites=('test_attitude3::test_a_designs_numbers_come_out_of_its_seven_runs',), item="attitude"),
    Mutation(
        id='attitude3-an-upset-that-dies-away-doubles',
        path='experiments/field/attitude3.py',
        find='return None if r <= 1e-9 else float(np.log(2.0) / r * beat)',
        replace='return float(np.log(2.0) / max(r, 1e-9) * beat)',
        defect='a hover whose upsets die away is given a time to double, some billions of beats: could not grow shares a column with grows slowly',
        suites=('test_attitude3::test_an_upset_of_a_hover_grows_as_the_closed_form_has_it',), item="attitude"),
    Mutation(
        id='attitude3-a-moment-is-moved-to-the-centre-of-mass-the-wrong-way',
        path='experiments/field/attitude3.py',
        find='return np.asarray(M, float) - np.cross(c, F)',
        replace='return np.asarray(M, float) + np.cross(c, F)',
        defect="the moment about the centre of mass is off by twice what the lift's arm from the body's centre makes: a design in trim reads as out of it",
        suites=('test_attitude3::test_a_machines_mass_is_its_bodys_and_its_sheets',), item="attitude"),
    Mutation(
        id='attitude3-what-a-wind-does-is-not-brought-to-the-hover',
        path='experiments/field/attitude3.py',
        find='return np.sqrt(k) * np.array([dF @ fwd, dF @ up, dM @ y]) / (2.0 * speed)',
        replace='return np.array([dF @ fwd, dF @ up, dM @ y]) / (2.0 * speed)',
        defect="a design that lifts several times its weight keeps the wind's forces of its full beat at the slower beat it would hover at: its upset is said to grow faster than it would",
        suites=('test_attitude3::test_a_designs_numbers_come_out_of_its_seven_runs',), item="attitude"),
    Mutation(
        id='attitude3-a-slope-is-read-from-one-side-of-the-wind',
        path='experiments/field/attitude3.py',
        find='dM = about(got[one]["moment"], got[one]["force"], c) - about(got[other]["moment"], got[other]["force"], c)\n        return np.sqrt(k) * np.array([dF @ fwd, dF @ up, dM @ y]) / (2.0 * speed)',
        replace='dM = 2.0 * (about(got[one]["moment"], got[one]["force"], c) - M0)\n        return np.sqrt(k) * np.array([dF @ fwd, dF @ up, dM @ y]) / (2.0 * speed)',
        defect="the pitching moment's slope with speed is read against the hover alone: what goes with the wind's square is taken for slope (alcid, 12 cells: it differed 36 times between two winds)",
        suites=('test_attitude3::test_a_designs_numbers_come_out_of_its_seven_runs',), item="attitude"),
    Mutation(
        id='attitude3-a-slope-that-is-another-in-half-the-wind-counts',
        path='experiments/field/attitude3.py',
        find='and (half is None or (agree is not None and agree <= AGREE)) and',
        replace='and',
        defect="how fast an upset grows is told from a pitching slope that half the wind gives twice as steep: the check each design is held nine ways for",
        suites=('test_attitude3::test_a_designs_numbers_come_out_of_its_seven_runs',), item="attitude"),
    Mutation(
        id='attitude3-a-reading-that-has-not-repeated-is-settled',
        path='experiments/field/attitude3.py',
        find='bool(abs(arm - before) <= REPEAT)',
        replace='True',
        defect="a design whose line of lift is still moving from one pair of beats to the next is told as settled (the butterfly at 16 cells: 0.020 wing lengths)",
        suites=('test_attitude3::test_a_designs_numbers_come_out_of_its_seven_runs',), item="attitude"),
    Mutation(
        id='attitude3-a-cards-pitching-moments-are-not-held-against-the-processors',
        path='experiments/field/attitude3.py',
        find='passed=bool(dF <= force and dM <= moment)',
        replace='passed=bool(dF <= force)',
        defect="a card whose pitching moments are another machine's passes as reading what the processor reads: the moments on a card had never been held against anything",
        suites=('test_attitude3::test_a_designs_numbers_come_out_of_its_seven_runs',), item="attitude"),
    Mutation(
        id='attitude3-the-winds-axes-are-taken-for-the-machines-own',
        path='experiments/field/attitude3.py',
        find='cos, sin = float(own @ up), float(own @ fwd)',
        replace='cos, sin = 1.0, 0.0',
        defect="what going forward does to a machine is read along the way the winds were given, which came from the archive's first three beats: up to 36 degrees from where its settled force points (manta, 48 cells)",
        suites=('test_attitude3::test_a_designs_numbers_come_out_of_its_seven_runs',), item="attitude"),
    Mutation(
        id='attitude3-a-machine-turned-far-from-the-winds-needs-one-pair-straight',
        path='experiments/field/attitude3.py',
        find='and (abs(sin) <= LEANT or (bw is not None and bw <= BENT)))',
        replace=')',
        defect="a machine whose own forward is as much the winds' up as their ahead has its upset told from a pair of winds whose moments are no straight line",
        suites=('test_attitude3::test_a_designs_numbers_come_out_of_its_seven_runs',), item="attitude"),
    Mutation(
        id='evolve3-the-search-reads-the-lift-of-its-first-three-beats',
        path='experiments/field/evolve3.py',
        find='BEATS = dict(t3.BEATS)  ',
        replace='BEATS = dict(s3.SHORT)  ',
        defect="the search ranks designs by a lift read while the flow is starting: 10 to 38 % above the settled one on six of ten starts' best, and 1.92 weights for one that cannot carry itself",
        suites=('test_evolve3::test_the_search_reads_a_lift_that_has_settled',), item="3D search"),
    Mutation(
        id='evolve3-the-search-swims-the-short-beats-of-the-first-search',
        path='experiments/field/evolve3.py',
        find='BEATS = dict(t3.BEATS)  ',
        replace='BEATS = dict(s3.SHORT, **t3.SURE)  ',
        defect="the search's pull is read over the second of two beats and its speed from 1.5 beats after it is let go: against longer runs of the same designs up to twice the pull and 2.4 times the speed",
        suites=('test_evolve3::test_the_search_reads_a_lift_that_has_settled',), item="3D search"),
    Mutation(
        id='trial3-a-pull-that-fell-from-the-beat-before-is-settled',
        path='experiments/field/worth3.py',
        find='q["settled"]["pull"] = near(float(np.linalg.norm(q["held"]["force"])), float(np.linalg.norm(q["held"]["before"])))',
        replace='q["settled"]["pull"] = True',
        defect="a pull still falling from one beat to the next is told as settled",
        suites=('test_evolve3::test_the_lift_that_is_told_is_the_lower_of_the_last_beats_and_those_before',), item="3D search"),
    Mutation(
        id='trial3-a-speed-still-rising-is-settled',
        path='experiments/field/worth3.py',
        find='q["settled"]["speed"] = near(float(np.linalg.norm(q["swim"]["before"])), float(np.linalg.norm(q["swim"]["earlier"])))',
        replace='q["settled"]["speed"] = True',
        defect="a machine still gathering speed in its last beat is told as swimming at a settled speed",
        suites=('test_evolve3::test_the_lift_that_is_told_is_the_lower_of_the_last_beats_and_those_before',), item="3D search"),
    Mutation(
        id='trial3-a-trials-numbers-do-not-say-what-they-were-read-over',
        path='experiments/field/trial3.py',
        find="beats={k: list(map(float, v)) for k, v in beats.items()}, settle=",
        replace="beats={k: list(map(float, v)) for k, v in BEATS.items()}, settle=",
        defect="every design's numbers are stamped with the trial's usual beats whatever they were read over: the stamp that is to keep a three-beat lift from being taken for an eight-beat one says eight",
        suites=('test_observe3::test_watching_changes_nothing',), item="3D search"),
    Mutation(
        id='trial3-a-lift-that-did-not-repeat-counts',
        path='experiments/field/worth3.py',
        find='if q["settled"]["lift"] is not False:',
        replace='if True:',
        defect="a design whose lift changes by a third from one pair of beats to the next has a worth all the same: the jellyfish whose settled lift is 0.24 of its weight was ranked by 1.92",
        suites=('test_evolve3::test_the_lift_that_is_told_is_the_lower_of_the_last_beats_and_those_before',), item="3D search"),
    Mutation(
        id='trial3-a-run-that-drifts-for-ever-has-settled',
        path='experiments/field/settle3.py',
        find='            if abs(drift) <= by:\n',
        replace='            if True:\n',
        defect="a reading that falls 2 % every beat without end is told as settled",
        suites=('test_evolve3::test_the_lift_that_is_told_is_the_lower_of_the_last_beats_and_those_before',), item="3D search"),
    Mutation(
        id='trial3-a-part-that-drifted-to-the-end-is-told',
        path='experiments/field/worth3.py',
        find='low = lambda t: None if t["settled"] is not True else max(t.get("low", t["value"] - t["error"]), 0.0)',
        replace='low = lambda t: max(t.get("low", t["value"] - t["error"]), 0.0)',
        defect="a pull that was still falling when its beats ran out is told as the mean of its last beats, and the design is ranked by it",
        suites=('test_evolve3::test_the_lift_that_is_told_is_the_lower_of_the_last_beats_and_those_before',), item="3D search"),
    Mutation(
        id='evolve3-the-search-reads-fixed-beats-again',
        path='experiments/field/evolve3.py',
        find='beats=BEATS, settle=SETTLE, steer=STEER, whole=bool(WHOLE) and STEER, looks=',
        replace='beats=BEATS, steer=STEER, whole=bool(WHOLE) and STEER, looks=',
        defect="the search runs every part for a number of beats somebody chose, settled or not",
        suites=('test_evolve3::test_the_search_reads_a_lift_that_has_settled',), item="3D search"),
    Mutation(
        id='evolve3-no-design-is-tried-again-with-half-the-step',
        path='experiments/field/evolve3.py',
        find='if not try_ and AGAIN and self.round % AGAIN_EVERY == 0:',
        replace='if False:',
        defect="a search runs for rounds with nothing held against a finer step: whether its numbers turn on the step is found out by a paid run afterwards, or not at all",
        suites=('test_evolve3::test_the_search_reads_a_lift_that_has_settled',), item="3D search"),
    Mutation(
        id='evolve3-a-folder-of-other-beats-is-gone-on-with',
        path='experiments/field/evolve3.py',
        find='old = 0 if try_ else sum(stale(q) for k in self.kinds.values() for q in k.Q)',
        replace='old = 0',
        defect="a search goes on in a folder whose lifts were read over the flow's first three beats: they are ranked with settled ones, the models learn from both and the bars are set by the higher",
        suites=('test_evolve3::test_the_search_reads_a_lift_that_has_settled',), item="3D search"),
    Mutation(
        id='attitude3-a-bent-moment-is-read-as-a-slope',
        path='experiments/field/attitude3.py',
        find='straight = bool(bu is not None and bu <= BENT and (',
        replace='straight = bool((',
        defect="how fast an upset grows is told from a pitching moment that is no straight line in the wind: at 16 cells the alcid's slope had the other sign from 12 cells, with the two winds' moments nowhere near each other's mirror",
        suites=('test_attitude3::test_a_designs_numbers_come_out_of_its_seven_runs',), item="attitude"),
    Mutation(
        id='cross3-a-machine-on-its-way-out-is-not-settled',
        path='experiments/field/cross3.py',
        find='self.settled = bool(held and settled and all(way == "out" for _, way in jobs))',
        replace='self.settled = False',
        defect="a machine's drives come on from nothing in the water, means and all: that is a stroke of its own, and a machine that then holds its drives still is pushed up by it (a jellyfish a quarter of a wing length, 8 cells, 2026-12-24)",
        suites=('test_cross3::test_a_machine_that_holds_its_drives_still_does_not_leave_the_water',), item="sea crossing"),
    Mutation(
        id='cross3-the-means-of-the-drives-come-on-with-their-swing',
        path='experiments/field/cross3.py',
        find='dev([0.0, 1.0, 1.0, 1.0, 1.0] * 2 + [0.0], np.float32)',
        replace='dev([1.0, 1.0, 1.0, 1.0, 1.0] * 2 + [0.0], np.float32)',
        defect="settled, the root's drives lose their means again while their swing comes on: the machine is taken out of the posture it was settled in and back, in the water",
        suites=('test_cross3::test_a_machine_begins_where_the_means_of_its_drives_have_it',), item="sea crossing"),
    Mutation(
        id='cross3-the-drives-do-not-follow-how-wet-the-sheets-are',
        path='experiments/field/cross3.py',
        find='self.s += (((w - self.lo) / self.wide).clip(0.0, 1.0) - self.s) * self.alpha',
        replace='self.s += 0.0 * (((w - self.lo) / self.wide).clip(0.0, 1.0) - self.s) * self.alpha',
        defect='left to follow, the drives stay at the set they began with: a machine that leaves the water goes on beating as in water',
        suites=('test_cross3::test_the_drives_stand_between_their_two_sets_by_how_wet_the_sheets_are',), item="sea crossing"),
    Mutation(
        id='cross3-a-design-is-turned-the-other-way-round',
        path='experiments/field/cross3.py',
        find='deg = math.degrees(math.atan2(up[0], up[2])) + (180.0 if down else 0.0)',
        replace='deg = -math.degrees(math.atan2(up[0], up[2])) + (180.0 if down else 0.0)',
        defect='a design is turned by the angle of what it pushes with the wrong sign: set to leave the water it pushes sideways or down',
        suites=('test_cross3::test_a_design_is_turned_to_push_up_or_down',), item="sea crossing"),
    Mutation(
        id='cross3-the-sheets-keep-the-airs-numbers-in-the-sea',
        path='experiments/field/cross3.py',
        find='q.P[k] = q.P[k] * ratio',
        replace='q.P[k] = q.P[k] * 1.0',
        defect="a sheet built in the air's units keeps its numbers where the unit is the water's density: eight hundred times as stiff and as heavy",
        suites=('test_cross3::test_wholly_in_air_or_in_water_the_seas_step_is_the_batchs',), item="sea crossing"),
    Mutation(
        id='cross3-out-of-the-water-is-read-at-the-bodys-centre',
        path='experiments/field/cross3.py',
        find='q["out"] = bool(q["fine"] and q["lowest_end"] >= CLEAR and q["w_end"] >= 0.0)',
        replace='q["out"] = bool(q["fine"] and q["z_end"] >= CLEAR and q["w_end"] >= 0.0)',
        defect="a machine counts as out of the water when its body's centre is clear of it, its wings still in",
        suites=('test_cross3::test_what_counts_as_out_of_the_water_and_as_in_it',), item="sea crossing"),
    Mutation(
        id='cross3-a-leap-counts-as-out-of-the-water',
        path='experiments/field/cross3.py',
        find='q["out"] = bool(q["fine"] and q["lowest_end"] >= CLEAR and q["w_end"] >= 0.0)',
        replace='q["out"] = bool(q["fine"] and q["lowest_end"] >= CLEAR)',
        defect='a machine that is clear of the water at the end but coming down counts as out: a leap is read as flight',
        suites=('test_cross3::test_what_counts_as_out_of_the_water_and_as_in_it',), item="sea crossing"),
    Mutation(
        id='cross3-in-the-water-with-a-wing-still-out',
        path='experiments/field/cross3.py',
        find='q["got_in"] = bool(q["fine"] and q["highest_end"] <= 0.0 and q["z_end"] <= -DEEP',
        replace='q["got_in"] = bool(q["fine"] and q["z_end"] <= -DEEP',
        defect='a machine counts as in the water with part of it still over the surface',
        suites=('test_cross3::test_what_counts_as_out_of_the_water_and_as_in_it',), item="sea crossing"),
    Mutation(
        id='cross3-not-measured-reads-as-does-not-swim',
        path='experiments/field/cross3.py',
        find='q["swims"] = None if (why[d] != "a beat in water after it touched" or swm is None) else',
        replace='q["swims"] = False if (why[d] != "a beat in water after it touched" or swm is None) else',
        defect="where the box ends a run before the reading could be taken, 'swims on' is written as no: could not be measured shares a value with measured and failed",
        suites=('test_cross3::test_what_counts_as_out_of_the_water_and_as_in_it',), item="sea crossing"),
    Mutation(
        id="surf3-a-face-node-weighs-as-a-whole-one",
        path="experiments/field/surf3.h",
        find='float e = fill_of(k, S.m[at], 1.0f + s.r), f[27];',
        replace='float e = 1.0f, f[27];',
        defect="a node at the surface is pulled down as if it were full of water, so a tank at rest does not rest: its top layer keeps falling into the one below",
        suites=("test_surf3::test_a_tank_at_rest_keeps_still_and_keeps_its_water",), item="3D water surface"),
    Mutation(
        id="surf3-the-populations-do-not-add-up-to-the-node",
        path="experiments/field/surf3.h",
        find='    f[13] += (float)(1.0 + (double)s.r - sum);\n',
        replace='',
        defect="in single numbers what leaves a node after collision is not its mass to the last bit, and not evenly: a tank at rest loses 2.2e-5 of its water in 8,000 steps",
        suites=("test_surf3::test_a_tank_at_rest_keeps_still_and_keeps_its_water",), item="3D water surface"),
    Mutation(
        id="surf3-the-space-over-the-water-is-a-wall",
        path="experiments/field/surf3.h",
        find='f[q] = E[q] + E[26 - q] - back_;',
        replace='f[q] = back_;',
        defect="what would arrive from the gas is what left the other way: the surface is a lid that holds the water, not a constant pressure, and a wave does not swing at its period",
        suites=("test_surf3::test_a_tanks_first_wave_swings_at_the_period_of_its_length",), item="3D water surface"),
    Mutation(
        id="surf3-a-new-face-node-begins-full",
        path="experiments/field/surf3.h",
        find='to = S_FACE; S.n[at] = 0.0f;',
        replace='to = S_FACE; S.n[at] = 1.0f;',
        defect="a gas node that becomes surface starts with a node's worth of water nobody gave it: a falling column grows",
        suites=("test_surf3::test_a_column_of_water_falls_on_a_dry_bed",), item="3D water surface"),
    Mutation(
        id="surf3-the-sliver-under-a-held-box-not-counted",
        path="experiments/field/surf3.py",
        find='now = self.sums[d, 2:5] / QF - self.grav[d, :3].astype(np.float64) * b["sliver"]',
        replace='now = self.sums[d, 2:5] / QF',
        defect="a body's lift is that of its whole cells only: a box set 2.7 deep is lifted as one 3 deep",
        suites=("test_surf3::test_a_box_held_in_the_water_feels_the_weight_of_what_it_displaces",), item="3D water surface"),
    Mutation(
        id="surf3-what-the-moving-wall-carries-counted-as-a-push",
        path="experiments/field/surf3.h",
        find='push[0] += cut(more * part * go.x - cx * over); push[1] += cut(more * part * go.y - cy * over); push[2] += cut(more * part * go.z - cz * over);',
        replace='push[0] += cut(-cx * over); push[1] += cut(-cy * over); push[2] += cut(-cz * over);',
        defect="the force on a body is counted in the tank's frame: a box that moves with the water under it is pushed out of it with rho u^2 a unit of area",
        suites=("test_surf3::test_a_box_that_moves_with_the_water_is_not_pushed_by_it",), item="3D water surface"),
    Mutation(
        id="surf3-a-free-body-is-pushed-by-the-water-it-carries",
        path="experiments/field/surf3.py",
        find='A, rhs = (M - float(c @ u)) * np.eye(3) + b["K"],',
        replace='A, rhs = M * np.eye(3) + b["K"],',
        defect="the same in a free body's own equation (as surf3 had it until 2026-12-23): let go with the water it loses a fifth of its speed in 50 steps",
        suites=("test_surf3::test_a_box_that_moves_with_the_water_is_not_pushed_by_it",), item="3D water surface"),
    Mutation(
        id="surf3-a-free-body-answers-the-moving-wall-a-step-late",
        path="experiments/field/surf3.py",
        find='A, rhs = (M - float(c @ u)) * np.eye(3) + b["K"], M * u + f + M * gv - gv * b["sliver"]',
        replace='A, rhs = (M - float(c @ u)) * np.eye(3), M * u + f - b["K"] @ u + M * gv - gv * b["sliver"]',
        defect="what the wall that moves takes off for the body's velocity is taken at the velocity of the step before: a thin light body doubles its speed every step",
        suites=("test_surf3::test_a_thin_light_plate_under_water_does_not_run_away",), item="3D water surface"),
    Mutation(
        id="flow3-image-across-a-half-turn-not-felt",
        path="experiments/field/flow3.h",
        find='for (int g = 0; g <= turn; g++) for (int im = 0; im < 8; im++) {',
        replace='for (int g = 0; g <= 0 * turn; g++) for (int im = 0; im < 8; im++) {',
        defect="in a box with a half turn a leaf keeps clear of its neighbour on one side only and passes through the image on the other",
        suites=("test_flow3::test_a_machine_whose_images_are_sheets_of_their_own_pushes_as_before",), item="3D search"),
    Mutation(
        id="flow3-a-sheet-across-the-mirror-pushes-twice",
        path="experiments/field/flow3.h",
        find='V3 J = H.share * exchange(',
        replace='V3 J = exchange(',
        defect="a sheet that stands across the box's mirror gives the fluid its push twice, once for each half",
        suites=("test_flow3::test_a_machine_whose_images_are_sheets_of_their_own_pushes_as_before",), item="3D search"),
    Mutation(
        id="flow3-images-drives-not-turned-round",
        path="experiments/field/design3.py",
        find='root[m].append(np.linalg.det(S).round() * D.root[m][k])',
        replace='root[m].append(D.root[m][k])',
        defect="a wing that was an image and is made a sheet of its own beats down while the other beats up",
        suites=("test_flow3::test_a_machine_whose_images_are_sheets_of_their_own_pushes_as_before",), item="3D search"),
    Mutation(
        id="flow3-friction-as-hard-as-pressure",
        path="experiments/field/flow3.h",
        find='return ((a - b) * dot(r, n)) * n + b * r; }',
        replace='return a * r; }',
        defect="a sheet holds the fluid along itself as it does across, so a plate along the stream is dragged many times too hard",
        suites=("test_flow3::test_a_sheet_along_the_stream_is_only_rubbed",), item="3D search"),
    Mutation(
        id="flow3-root-drives-work-not-counted",
        path="experiments/field/flow3.h",
        find='lead = all - flap - spin, net = all,',
        replace='lead = all - flap - spin, net = 0.0f,',
        defect="what the drives at the root spend is left out of a machine's power, so it flies for nothing",
        suites=("test_flow3::test_what_the_drives_at_the_root_spend_the_fluid_gets",), item="3D search"),
    Mutation(
        id="flow3-the-points-that-carry-a-frame-feel-nothing",
        path="experiments/field/flow3.h",
        find='V3 x = at(X, n), f = undo(M, n, i, j, n1, n2) + carry(H, P, X, act, M, n, i, j);',
        replace='V3 x = at(X, n), f = undo(M, n, i, j, n1, n2);',
        defect="the rest shape is laid in frames that turn with the sheet, and the points that carry the frames feel nothing: the elastic force is no energy's slope, and a wing that is turned while its bend changes is given energy by nothing (hawkmoth in air: the root spends 0.14 of what the fluid gets)",
        suites=("test_flow3::test_the_elastic_force_is_the_slope_of_one_energy", "test_flow3::test_what_the_root_spends_on_a_curved_wing_the_fluid_gets"), item="3D search"),
    Mutation(
        id="flow3-the-steps-matrix-holds-the-frames-still",
        path="experiments/field/flow3.h",
        find='V3 th = turned(f, at(v, up) - at(v, dn), at(v, ri) - at(v, le));',
        replace='V3 th = v3(0, 0, 0);',
        defect="the matrix of the implicit step takes the frames as fixed where the force lets them turn: it is not that force's slope, nor the same either way round, and the step solves another equation than the one it is given",
        suites=("test_flow3::test_the_elastic_force_is_the_slope_of_one_energy",), item="3D search"),
    Mutation(
        id="flow3-each-face-sums-the-coarser-node-in-its-own-order",
        path="experiments/field/flow3.h",
        find='int o[3] = {c % 3, (c / 3) % 3, c / 9}, p = o[u], q = o[w], r = o[e], at = r * 81',
        replace='int o[3] = {c % 3, (c / 3) % 3, c / 9}, p = o[0], q = o[1], r = o[2], at = r * 81',
        defect="a coarser node under the edge of the finer box is written by the patches of two faces, each summing the finer nodes in its own order: the last bit is whoever wrote last, and the flow depends on how threads or blocks were scheduled",
        suites=("test_flow3::test_the_coarser_level_is_the_same_whichever_patch_writes_last",), item="3D search"),
    Mutation(
        id="flow3-the-rest-inverse-stays-as-the-sheet-lay-at-rest",
        path="experiments/field/flow3.h",
        find='Frame now = frame_at(X, n, i, j, n1, n2); set(A, n, now.e1);',
        replace='Frame now = frame_at(P + X00 * SN, n, i, j, n1, n2); set(A, n, now.e1);',
        defect="the inverse of the step's matrix at rest is used in the frames of the rest shape, not in those the points carry now: once the sheet has turned it is the inverse of another matrix, and the solver needs many steps again",
        suites=("test_flow3::test_a_stiff_sheets_step_is_solved_and_in_a_few_steps",), item="3D search"),
    Mutation(
        id="machine3-the-rest-inverse-leaves-out-the-fluids-layers",
        path="experiments/field/machine3.py",
        find='Q = sh.inverse() if sh.choose() else None',
        replace='Q = sh.inverse(wet=False) if sh.choose() else None',
        defect="the inverse the solver leans on is that of the sheet's own mass and stiffness, without the layers of fluid it carries: for a light sheet in water it is the inverse of a matrix a hundred times lighter across the sheet",
        suites=("test_flow3::test_a_stiff_sheets_step_is_solved_and_in_a_few_steps",), item="3D search"),
    Mutation(
        id="machine3-no-sheet-is-given-the-inverse-it-needs",
        path="experiments/field/machine3.py",
        find="            self.H.pre = int(self.spread() > self.most())",
        replace="            self.H.pre = 0",
        defect="a sheet left to choose always keeps each point's own part, however stiff: on a stiff one the solver stops at its limit far from the answer and books the drives several times the work (2.7 times on the flapped plate of 2026-12-23)",
        suites=("test_flow3::test_a_stiff_sheets_step_is_solved_and_in_a_few_steps",), item="3D search"),
    Mutation(
        id="machine3-every-sheet-is-given-the-inverse",
        path="experiments/field/machine3.py",
        find="            self.H.pre = int(self.spread() > self.most())",
        replace="            self.H.pre = 1",
        defect="a sheet left to choose always takes the inverse of its matrix at rest: the card spends 0.2 ms on every use where a few microseconds would do (a small batch ran 1.5 to 1.75 times as long, 2026-12-23)",
        suites=("test_flow3::test_a_stiff_sheets_step_is_solved_and_in_a_few_steps",), item="3D search"),
    Mutation(
        id="machine3-the-matrix-at-rest-holds-the-frames-still",
        path="experiments/field/machine3.py",
        find='(V[:, 1:-1] - V[:, :-2]) - np.cross(th, laid(f, P[R11:R11 + 3]))[:, 1:-1])',
        replace='(V[:, 1:-1] - V[:, :-2]) - 0 * np.cross(th, laid(f, P[R11:R11 + 3]))[:, 1:-1])',
        defect="the matrix that Python writes out for the inverse takes the frames along the span as fixed, where the solver lets them turn: it is not the solver's matrix on a curved sheet",
        suites=("test_flow3::test_the_matrix_at_rest_is_the_solvers",), item="3D search"),
    Mutation(
        id="flow3-a-free-body-forgets-its-sheets",
        path="experiments/field/flow3.h",
        find='for (int k = 0; k < 6; k++) { C[k] *= q[2]; S[k] =',
        replace='for (int k = 0; k < 6; k++) { C[k] *= 0.0f; S[k] =',
        defect="a body let go in water takes what its sheets asked of it a step ago for what they will ask now, whatever it does: it answers them late and runs away",
        suites=("test_flow3::test_a_machine_let_go_with_its_drives_still_stays_where_it_is",), item="3D search"),
    Mutation(
        id="flow3-what-a-sheet-asks-leaves-out-its-own-mass",
        path="experiments/field/flow3.h",
        find='if (n < N) { y = (P[MS * SN + n] + P[ME * SN + n]) * at(Y, n); if (buf) y = y + layer(H, E, Y, n); }',
        replace='if (n < N) { if (buf) y = y + layer(H, E, Y, n); }',
        defect="what a sheet is reckoned to ask of its body leaves out the sheet's own mass: along itself, where the fluid holds it little, it is taken to ask next to nothing",
        suites=("test_flow3::test_what_a_sheet_asks_of_its_body_is_found_as_it_is",), item="3D search"),
    Mutation(
        id="free3-a-still-rotor-goes-on-turning",
        path="experiments/field/free3.py",
        find='    E.turn = 0.0\n',
        replace='',
        defect="the still twin of a machine whose root goes round keeps turning, so what it does is not what the solver alone makes",
        suites=("test_flow3::test_a_still_twin_is_still_in_every_drive_and_an_upright_fin_beats_sideways",), item="3D search"),
    Mutation(
        id="design3-one-stiffness-cap-on-every-grid",
        path="experiments/field/design3.py",
        find='same = len(cap) == 4 or abs(cells - CAPPED) < 1e-9',
        replace='same = True',
        defect="a point's stiffness cap is one number on every grid: the finer the sheet, the softer the wing it is cut down to, and a check on a finer grid checks another machine",
        suites=("test_flow3::test_a_points_stiffness_cap_cuts_the_same_wing_on_every_grid",), item="3D search"),
    Mutation(
        id="design3-the-caps-are-given-for-another-grid",
        path="experiments/field/design3.py",
        find='CAPPED = 48.0 ',
        replace='CAPPED = 64.0 ',
        defect="the caps are the numbers given at 64 cells, not at 48 where every design of the search was judged: they cut each of them otherwise than they did",
        suites=("test_flow3::test_a_points_stiffness_cap_cuts_the_same_wing_on_every_grid",), item="3D search"),
    Mutation(
        id="design3-the-twist-keeps-all-its-stiffness-on-a-finer-grid",
        path="experiments/field/design3.py",
        find='for key, between in ((m3.K11, False), (m3.K22, False), (m3.K12, True)):',
        replace='for key, between in ((m3.K11, False), (m3.K22, False)):',
        defect="on a grid other than that of the cap a sheet bends as it does there but twists with all its own stiffness: a wing that feathers less the finer the grid",
        suites=("test_flow3::test_a_points_stiffness_cap_cuts_the_same_wing_on_every_grid",), item="3D search"),
    Mutation(
        id="design3-a-sheet-three-cells-thick-on-every-grid",
        path="experiments/field/design3.py",
        find='thick=3.0 * cells / CAPPED if thick is None else thick,',
        replace='thick=3.0 if thick is None else thick,',
        defect="the sheet is as hard to stretch as a solid three cells thick whatever the grid: on a grid twice as fine the same sheet is four times as hard to stretch, and billows less",
        suites=("test_flow3::test_a_points_stiffness_cap_cuts_the_same_wing_on_every_grid",), item="3D search"),
    Mutation(
        id="trial3-all-are-read-at-the-slowest-ones-beats",
        path="experiments/field/trial3.py",
        find='T[i]["air"] = read(R, d, last, total)',
        replace='T[i]["air"] = read(R, d, last)',
        defect="every machine of a batch is read over the last beats before the batch's end, which is the slowest's: a quicker one is read some beats of its own later than it would be alone, and what it reads turns on what else is in the batch",
        suites=("test_flow3::test_a_machine_reads_the_same_alone_and_beside_a_slower_one",), item="3D search"),
    Mutation(
        id="trial3-all-are-let-go-when-the-slowest-is",
        path="experiments/field/trial3.py",
        find='then.setdefault(let[d], []).append(lambda d=d: R.free(wings, only=(d,)))',
        replace='then.setdefault(max(let), []).append(lambda d=d: R.free(wings, only=(d,)))',
        defect="every machine of a batch is let go in the water when the slowest has done its beats held: a quicker one starts to swim later, and at another point of its stroke, than it would alone",
        suites=("test_flow3::test_a_machine_reads_the_same_alone_and_beside_a_slower_one",), item="3D search"),
    Mutation(
        id="trial3-what-one-grid-could-not-read-counts-as-agreed",
        path="experiments/field/worth3.py",
        find='        if (a is None) != (c is None):\n            lacking.append(k)\n',
        replace='',
        defect="a number that one grid gives and the other cannot (a design too fast to follow on the finer grid, or one that no longer lifts) is left out of the comparison: the design is confirmed on the numbers that are left",
        suites=("test_evolve3::test_a_design_is_confirmed_only_if_two_grids_agree",), item="3D search"),
    Mutation(
        id="trial3-the-higher-lift-of-two-grids-is-quoted",
        path="experiments/field/worth3.py",
        find='lift=min(lift) if len(lift) == 2 else None)',
        replace='lift=max(lift) if len(lift) == 2 else None)',
        defect="of a design read on two grids the higher lift is the one quoted: the number that is told is the hopeful one (the user, 2026-12-23: rather too low than too high)",
        suites=("test_evolve3::test_a_design_is_confirmed_only_if_two_grids_agree",), item="3D search"),
    Mutation(
        id="trial3-the-higher-lift-of-the-last-beats-is-told",
        path="experiments/field/worth3.py",
        find='            lift = min(lift, before)',
        replace='            lift = max(lift, before)',
        defect="of the last beats in air and the beats before them the higher lift is the one told: a flow that does not repeat is read at its best moment (the user, 2026-12-23: rather too low than too high)",
        suites=("test_evolve3::test_the_lift_that_is_told_is_the_lower_of_the_last_beats_and_those_before",), item="3D search"),
    Mutation(
        id="trial3-a-lift-that-does-not-repeat-is-said-to",
        path="experiments/field/worth3.py",
        find='near = lambda a, b: bool(abs(a - b) <= REPEATS * max(a, b))',
        replace='near = lambda a, b: bool(abs(a - b) <= 1.0 * max(a, b))',
        defect="every lift is said to repeat from one pair of beats to the next, whatever it does: a design whose flow never settles is listed like one whose flow does",
        suites=("test_evolve3::test_the_lift_that_is_told_is_the_lower_of_the_last_beats_and_those_before",), item="3D search"),
    Mutation(
        id="evolve3-the-weight-counts-gently",
        path="experiments/field/worth3.py",
        find='STEEP = dict(lift_weight=4.0,',
        replace='STEEP = dict(lift_weight=1.0,',
        defect="a machine that lifts 0.4 of its weight counts nearly as much as one that lifts it all, and the search goes for cheap lift that carries nothing",
        suites=("test_evolve3::test_one_number_of_five",), item="3D search"),
    Mutation(
        id="evolve3-stiffness-free-of-mass",
        path="experiments/field/genome3.py",
        find="            q.stiff = q.stiff - over(q, q0)\n",
        replace="",
        defect="a design may be as light as the genome allows and keep its start's stiffness: a material that no wing is made of",
        suites=("test_evolve3::test_a_lighter_wing_is_a_thinner_one",), item="3D search"),
    Mutation(
        id="evolve3-another-grid-is-gone-on-with",
        path="experiments/field/evolve3.py",
        find=' or r.get("cells") != float(CELLS) or r.get("tip") != float(TIP) or r.get("thin") != g3.THIN',
        replace="",
        defect="a folder read on a coarser grid, with another step or of another genome rule is gone on with as if its numbers were the search's own",
        suites=("test_evolve3::test_the_search_reads_a_lift_that_has_settled",), item="3D search"),
    Mutation(
        id="evolve3-a-paid-search-goes-on-with-starts-that-did-not-settle",
        path="experiments/field/evolve3.py",
        find='        if firm < math.ceil(STOPS["settled"] * len(own) - 1e-9):',
        replace="        if firm < 0:",
        defect="a paid search goes on when most of its starts have no air reading that settled: every later round is ranked on readings that were cut off at the cap",
        suites=("test_evolve3::test_a_paid_search_stops_by_what_was_written_before_it",), item="3D search"),
    Mutation(
        id="evolve3-a-round-dearer-than-written-is-gone-on-with",
        path="experiments/field/evolve3.py",
        find='seconds * price > STOPS["dollars"]:',
        replace='seconds * price > 1e9:',
        defect="a paid search whose round costs more than was written before it runs on until the money is gone",
        suites=("test_evolve3::test_a_paid_search_stops_by_what_was_written_before_it",), item="3D search"),
    Mutation(
        id="audit3-two-machines-far-apart-count-as-alike",
        path="experiments/field/audit3.py",
        find='all(v[0] is None or v[0] <= bar for v in r["off"].values())',
        replace='all(v[0] is None or v[0] <= 1e9 for v in r["off"].values())',
        defect="a card whose numbers are far from the processor's passes the comparison before a paid search, which then runs on numbers no one has held against anything",
        suites=("test_evolve3::test_two_machines_are_alike_only_within_the_bar",), item="3D search"),
    Mutation(
        id="trial3-workers-crowd-one-another-with-threads",
        path="experiments/field/trial3.py",
        find='    return {} if workers < 2 or env.get("OPENBLAS_NUM_THREADS") == "1" else dict(OPENBLAS_NUM_THREADS="1")',
        replace="    return {}",
        defect="the processes that build machines start a thread for every processor each: on a rented card the builds take minutes while the card stands idle and is paid for",
        suites=("test_evolve3::test_processes_that_build_side_by_side_keep_to_a_thread_each",), item="3D search"),
    Mutation(
        id="design3-a-sheet-with-nothing-left-passes-as-buildable",
        path="experiments/field/design3.py",
        find='            return f"{m}: {e}"',
        replace='            return ""',
        defect="a design that cannot be built reaches the trial, where it ends the whole round and the paid run with it",
        suites=("test_evolve3::test_a_draw_that_cannot_be_built_is_mended_before_the_trial",), item="3D search"),
    Mutation(
        id="evaluate3-a-run-brought-back-keeps-what-it-had-become",
        path="experiments/field/evaluate3.py",
        find="        for o, v in self.arrays:\n            o[...] = v\n",
        replace="        for o, v in self.arrays:\n            pass\n",
        defect="a flight flown a second time from where the first began starts from where the first ended: what differs between the two is no longer what the machine was told",
        suites=("test_turn3::test_a_batch_brought_back_to_where_it_stood_goes_as_it_went",), item="3D flow"),
    Mutation(
        id="evolve3-rows-flown-the-old-way-are-ranked-with-the-new",
        path="experiments/field/evolve3.py",
        find='r.get("steer", False) != (STEERED if STEER else False)',
        replace='False',
        defect="designs whose steering was read off one flight, where drifting counted as steering, are ranked with ones read off two flights from one state, and a folder of them is gone on with",
        suites=("test_evolve3::test_the_search_reads_a_lift_that_has_settled",), item="3D search"),
    Mutation(
        id="trial3-a-machine-that-takes-no-notice-is-steered",
        path="experiments/field/trial3.py",
        find="    return float(answer / seconds / G * abs(answer) / (abs(answer) + abs(drift))) if abs(answer) + abs(drift) > 0 else 0.0",
        replace="    return float((answer + drift) / seconds / G)",
        defect="what a machine does whatever it is told counts as going where it is sent: the search breeds machines that drift or climb and cannot stop (the second search, 2026-12-27)",
        suites=("test_evolve3::test_a_machine_is_steered_only_by_what_it_does_because_it_was_told",), item="3D search"),
    Mutation(
        id="observe3-a-move-is-taken-whatever-the-flow-reads",
        path="experiments/field/observe3.py",
        find="        took = got[best] > got[0]\n",
        replace="        took = True\n",
        defect="what a design's maps propose is taken without the flow's word: an estimate that was shown to point the wrong way near a good design (RESULT_OBSERVE3.md) changes the shape unchecked",
        suites=("test_observe3::test_a_design_is_changed_only_by_what_the_flow_then_reads_better",), item="3D search"),
    Mutation(
        id="observe3-a-change-of-shape-is-kept-whatever-the-flow-reads",
        path="experiments/field/observe3.py",
        find="        kept = bool(may)\n",
        replace="        kept = True\n",
        defect="what a reading of a watched run proposes for the shape is taken without the flow's word: none of the readings is the flow, and at 12 cells most changes that take material read worse",
        suites=("test_observe3::test_the_places_of_a_round_go_to_the_sources_whose_changes_read_better",), item="3D search"),
    Mutation(
        id="observe3-the-places-of-a-round-are-dealt-whatever-was-learned",
        path="experiments/field/observe3.py",
        find="rng.beta(1 + tally.get(a, (0, 0))[0], 1 + tally.get(a, (0, 0))[1] - tally.get(a, (0, 0))[0])",
        replace="rng.random()",
        defect="a source whose changes never read better keeps its share of every round: the places are dealt by lot and not by what worked, which is the fixed share by hand that this replaces",
        suites=("test_observe3::test_the_places_of_a_round_go_to_the_sources_whose_changes_read_better",), item="3D search"),
    Mutation(
        id="observe3-a-change-the-solver-does-not-see-is-put-to-the-flow",
        path="experiments/field/observe3.py",
        find="        if abs(sum(area) - sum(area0)) * cells ** 2 >= SEEN_AT_LEAST:\n",
        replace="        if True:\n",
        defect="a change of shape finer than the grid shows goes through the flow beside the design it came from: two runs of the same sheets, whose difference is the batch's own (0.3 to 0.8 % at 12 cells), counted for or against a source",
        suites=("test_observe3::test_a_shape_is_changed_place_by_place_and_only_where_the_solver_sees_it",), item="3D search"),
    Mutation(
        id="observe3-material-is-taken-at-the-held-end",
        path="experiments/field/observe3.py",
        find="        can = on & free_end\n",
        replace="        can = on\n",
        defect="a change cuts the sheet where it is held: what is left hangs on nothing and `genome3.trim` takes the whole wing away",
        suites=("test_observe3::test_a_shape_is_changed_place_by_place_and_only_where_the_solver_sees_it",), item="3D search"),
    Mutation(
        id="observe3-what-a-place-gives-is-read-as-what-taking-it-gives",
        path="experiments/field/observe3.py",
        find="r(per(worth(-(df * ww).sum(0), -(dp * ww).sum(0))))",
        replace="r(per(worth((df * ww).sum(0), (dp * ww).sum(0))))",
        defect="the sign of every reading that comes from the load: material is proposed to be taken where it carries the machine and added where it works against it",
        suites=("test_observe3::test_every_reading_of_a_record_says_where_material_is_worth_taking_or_adding",), item="3D search"),
    Mutation(
        id="observe3-the-fluid-is-read-off-the-grid-at-another-place",
        path="experiments/field/observe3.py",
        find="    at = np.asarray(x, float).T[::-1]\n",
        replace="    at = np.asarray(x, float).T\n",
        defect="the fluid's velocity and vorticity are read with the grid's axes in the wrong order: every reading of the fluid beside the sheet is of some other place, and nothing fails",
        suites=("test_observe3::test_the_record_tells_pressure_from_friction_and_reads_the_fluid_itself",), item="3D search"),
    Mutation(
        id="evolve3-a-change-of-shape-the-flow-did-not-read-better-is-kept",
        path="experiments/field/evolve3.py",
        find="            if took:\n                k.shapes.append(np.asarray(r[\"free\"], float))\n",
        replace="            if True:\n                k.shapes.append(np.asarray(r[\"free\"], float))\n",
        defect="a start's shape is replaced after every round whether or not any change read better in the flow: the search's designs are then made with shapes nothing stands behind",
        suites=("test_evolve3::test_a_start_carries_the_shape_the_flow_kept_and_its_rows_say_which",), item="3D search"),
    Mutation(
        id="evolve3-a-row-does-not-say-which-shape-it-was-made-with",
        path="experiments/field/evolve3.py",
        find="            q[\"shape\"] = len(self.kinds[n].shapes) - 1",
        replace="            q[\"shape\"] = 0",
        defect="a design is built again (for a film, the surface, a second look) with the shape the start began with, not the one it was tried with: another machine under the same row",
        suites=("test_evolve3::test_a_start_carries_the_shape_the_flow_kept_and_its_rows_say_which",), item="3D search"),
    Mutation(
        id="trial3-the-second-swim-does-not-start-where-the-first-did",
        path="experiments/field/trial3.py",
        find="        for sign in (1.0, -1.0):\n            K.back()\n            then = {}\n",
        replace="        for sign in (1.0, -1.0):\n            then = {}\n",
        defect="the swims of a pair no longer start from one state: what the machine does whatever it is told is then read as its answer to the telling, the flaw of the first flight score (CLAUDE.md, measurement rule 8)",
        suites=("test_evolve3::test_a_swimmer_that_takes_no_notice_reads_nothing_and_one_that_is_told_does",), item="3D search"),
    Mutation(
        id="trial3-a-machine-that-is-not-swimming-is-given-a-reading",
        path="experiments/field/trial3.py",
        find="        if not np.isfinite(speed) or speed <= 0:\n            out.append(dict(faster=None, veer=None, paces=None))",
        replace="        if False:\n            out.append(dict(faster=None, veer=None, paces=None))",
        defect="a machine with no speed has no way along which to read its answer; it is given a number all the same",
        suites=("test_evolve3::test_a_swimmer_that_takes_no_notice_reads_nothing_and_one_that_is_told_does",), item="3D search"),
    Mutation(
        id="trial3-a-swimmer-that-takes-no-notice-counts-as-one-never-told",
        path="experiments/field/worth3.py",
        find="        if q.get(k) is not None:\n            x.append(counts(k, max(q[k], FLOOR * half(k))))",
        replace="        if q.get(k):\n            x.append(counts(k, max(q[k], FLOOR * half(k))))",
        defect="a reading of exactly nothing (the machine took no notice of what it was told) is left out of the worth like a missing one: measured zero and could not measure share a value, and deaf swimmers rank with the best",
        suites=("test_evolve3::test_a_swimmer_that_takes_no_notice_reads_nothing_and_one_that_is_told_does",), item="3D search"),
    Mutation(
        id='flow3-what-a-machine-is-told-does-not-reach-its-muscles',
        path='experiments/field/flow3.h',
        find='return (1.0f + wider(H, B)) * muscle(P, n, c, H, t - B[B_WAKE]); }',
        replace='return muscle(P, n, c, H, t - B[B_WAKE]); }',
        defect="told to beat wider, a sheet's own muscles do what they did: a machine that swims by them (manta, jellyfish) reads exactly 0 for what it was told, as it did until 2026-12-28",
        suites=('test_flow3::test_what_the_muscles_spend_the_fluid_gets',), item="3D search"),
    Mutation(
        id='flow3-the-work-of-muscles-told-to-beat-wider-is-booked-as-if-untold',
        path='experiments/field/flow3.h',
        find='a0 = flexed(P, n, c, H, t, B), before = t >= tick ? flexed(P, n, c, H, t - tick, B) : a0;',
        replace='a0 = muscle(P, n, c, H, t), before = t >= tick ? muscle(P, n, c, H, t - tick) : a0;',
        defect='the sheet bends by what it is told and the work of its muscles is booked by what they would have done untold: the books of a told machine no longer close',
        suites=('test_flow3::test_what_the_muscles_spend_the_fluid_gets',), item="3D search"),
    Mutation(
        id='flow3-what-the-two-sides-are-told-apart-shifts-both-the-same-way',
        path='experiments/field/flow3.h',
        find='return B[B_SHIFT] + H.side * B[B_SHIFT_APART]; }',
        replace='return B[B_SHIFT] + B[B_SHIFT_APART]; }',
        defect='a shift the two sides of a whole machine are to take opposite ways is taken the same way by both: nothing yaws or rolls it',
        suites=('test_turn3::test_a_machine_built_whole_is_its_own_mirror_image',), item="3D search"),
    Mutation(
        id='flow3-what-the-two-sides-are-told-apart-widens-neither',
        path='experiments/field/flow3.h',
        find='return B[B_WIDER] + H.side * B[B_WIDER_APART] + H.fore * B[B_WIDER_FORE]; }',
        replace='return B[B_WIDER] + H.fore * B[B_WIDER_FORE]; }',
        defect='a widening told to one side and taken from the other reaches neither',
        suites=('test_turn3::test_a_machine_built_whole_is_its_own_mirror_image',), item="3D search"),
    Mutation(
        id='flow3-the-root-takes-no-notice-of-its-side',
        path='experiments/field/flow3.h',
        find='const float more = wider(H, B), shift = shifted(H, B);',
        replace='const float more = B[B_WIDER], shift = B[B_SHIFT];',
        defect='the flap at the root is told what the whole machine is told and nothing of its own side',
        suites=('test_turn3::test_a_machine_built_whole_is_its_own_mirror_image',), item="3D search"),
    Mutation(
        id='flow3-a-mirror-does-not-push-as-the-image-behind-it',
        path='experiments/field/flow3.h',
        find='                    if (im & ~walls) continue;                 // across the mirrors it stands for its image in, each alone and together',
        replace='                    if (im) continue;',
        defect='a sheet that stands for its image in a mirror is not met by that image: a wing can pass through the middle plane, and a machine built as a half is another machine than the same one built whole',
        suites=('test_turn3::test_a_whole_machine_pushes_as_its_half_and_its_image_do',), item="3D search"),
    Mutation(
        id='flow3-a-sheet-across-the-mirror-is-met-twice',
        path='experiments/field/flow3.h',
        find='const int walls = (Hs[s].wall[0] ? 1 : 0) | (Hs[s].wall[1] ? 2 : 0) | (Hs[s].wall[2] ? 4 : 0);',
        replace='const int walls = (H.wall[0] ? 1 : 0) | (H.wall[1] ? 2 : 0) | (H.wall[2] ? 4 : 0);',
        defect="the images are those of the pushed point's own sheet, not of the sheet that pushes: a tail that stands across the mirror, and is there whole already, pushes a wing once more as its own image",
        suites=('test_turn3::test_a_mirror_pushes_as_what_stands_behind_it_and_a_sheet_across_it_once',), item="3D search"),
    Mutation(
        id='evolve3-a-row-read-under-the-old-mirror-is-ranked',
        path='experiments/field/evolve3.py',
        find=' or r.get("contact") != record3.CONTACT',
        replace='',
        defect="a row read while a mirror kept sheets off by a law of its own is ranked with rows read since: the butterfly's drives read half as much again there",
        suites=('test_evolve3::test_the_search_reads_a_lift_that_has_settled',), item="3D search"),
    Mutation(
        id='check48-nothing-read-of-whole-against-half-passes',
        path='experiments/field/run_check48_card.py',
        find='    return bool(most) and all(v[k] <= SAME[k]',
        replace='    return all(v[k] <= SAME[k]',
        defect="the card's check of a whole machine against its half passes when no start was read: could not measure is taken for agreed",
        suites=('test_turn3::test_the_card_drivers_bar_for_a_whole_machine_against_its_half',), item="3D search"),
    Mutation(
        id='check48-whole-against-half-by-sign',
        path='experiments/field/run_check48_card.py',
        find='{k: max(map(abs, q[k])) for k in SAME}',
        replace='{k: max(q[k]) for k in SAME}',
        defect="a whole machine whose drives spend half of what its half's do passes the card's check: only a difference upward is held against the bar",
        suites=('test_turn3::test_the_card_drivers_bar_for_a_whole_machine_against_its_half',), item="3D search"),
    Mutation(
        id='whole3-two-builds-held-against-a-nudge-by-sign',
        path='experiments/field/whole3.py',
        find='    size = lambda v: [abs(float(x)) for x in v]',
        replace='    size = lambda v: [float(x) for x in v]',
        defect="a whole machine whose drives spend less than its half's is never further from it than a nudge: the difference is read with its sign",
        suites=('test_turn3::test_two_builds_are_held_against_a_build_nudged',), item="3D search"),
    Mutation(
        id='whole3-apart-needs-all-three',
        path='experiments/field/whole3.py',
        find='"apart" if any(a > TENFOLD * n for a, n in last)',
        replace='"apart" if all(a > TENFOLD * n for a, n in last)',
        defect='two builds whose fluid power differs by ten nudges are not called apart unless force and drives differ so too',
        suites=('test_turn3::test_two_builds_are_held_against_a_build_nudged',), item="3D search"),
    Mutation(
        id='observe3-a-change-within-its-beats-scatter-is-taken',
        path='experiments/field/observe3.py',
        find='if c["better"] and c["sure"] is not False]',
        replace='if c["better"]]',
        defect='a change that reads better by less than its own beats scatter is taken: of six changes that change nothing one is taken six rounds in seven',
        suites=('test_observe3::test_the_places_of_a_round_go_to_the_sources_whose_changes_read_better',), item="3D search"),
    Mutation(
        id='observe3-each-of-a-rounds-changes-has-the-whole-chance',
        path='experiments/field/observe3.py',
        find='w["chance"] * len(C) < sure',
        replace='w["chance"] < sure',
        defect="each of a round's changes is held to the chance meant for all of them together: with six, one that changes nothing is taken in a quarter of the rounds",
        suites=('test_observe3::test_the_places_of_a_round_go_to_the_sources_whose_changes_read_better',), item="3D search"),
    Mutation(
        id='observe3-beats-that-had-not-settled-tell-a-gain',
        path='experiments/field/observe3.py',
        find='        if t.get("settled") is not True or f is None or w is None or len(f) - int(t["since"]) < 3:',
        replace='        if t.get("settled") is None or f is None or w is None or len(f) - int(t["since"]) < 3:',
        defect='a run whose reading still drifts is held against its base as if it had settled: the drift is read as a gain',
        suites=('test_observe3::test_a_change_is_taken_only_beyond_what_its_beats_scatter',), item="3D search"),
    Mutation(
        id='evolve3-the-best-stands-alone',
        path='experiments/field/evolve3.py',
        find='max(w if q.get("worth_high") is None else q["worth_high"] * w / q["worth"], ',
        replace='max(w, ',
        defect="what is reported as found is the single highest worth: a design that its own beats' scatter does not tell from it is left out",
        suites=('test_evolve3::test_a_worth_has_a_band_and_the_best_is_a_group',), item="3D search"),
    Mutation(
        id='trial3-the-band-is-no-wider-than-the-worth',
        path='experiments/field/worth3.py',
        find='else t["value"] + t["error"]\n    lift, pull, speed = (top(',
        replace='else t["value"] - t["error"]\n    lift, pull, speed = (top(',
        defect="the top of a worth's band is taken a standard error low as the worth is: every band has no width and no design is ever with the best",
        suites=('test_evolve3::test_a_worth_has_a_band_and_the_best_is_a_group',), item="3D search"),
    Mutation(
        id='evolve3-a-design-read-twice-stands-by-the-higher',
        path='experiments/field/evolve3.py',
        find='else min(q["worth"], two["worth"])',
        replace='else max(q["worth"], two["worth"])',
        defect='a design that was read twice stands by the higher of its two worths: the lucky reading is the one that is kept',
        suites=('test_evolve3::test_a_starts_best_is_read_once_more_and_what_a_reading_scatters_by_is_measured',), item="3D search"),
    Mutation(
        id='evolve3-no-design-is-read-once-more',
        path='experiments/field/evolve3.py',
        find='key=lambda i: -k.Q[i]["worth"])[:TWICE]]\n        return out',
        replace='key=lambda i: -k.Q[i]["worth"])[:0]]\n        return out',
        defect="no design is ever read a second time: what a reading scatters by stays the typed number, and a start's best stands on one reading",
        suites=('test_evolve3::test_a_starts_best_is_read_once_more_and_what_a_reading_scatters_by_is_measured',), item="3D search"),
    Mutation(
        id='evolve3-a-pairs-difference-is-taken-for-one-readings-scatter',
        path='experiments/field/evolve3.py',
        find='float(np.sqrt(np.mean(np.square(v)) / 2.0)) if v else None',
        replace='float(np.sqrt(np.mean(np.square(v)))) if v else None',
        defect='the difference of two readings is taken for the scatter of one: every band is wider by the square root of two',
        suites=('test_evolve3::test_a_starts_best_is_read_once_more_and_what_a_reading_scatters_by_is_measured',), item="3D search"),
    Mutation(
        id='evolve3-the-leading-group-takes-no-notice-of-the-scatter',
        path='experiments/field/evolve3.py',
        find='w * math.exp(2.0 * spread) if spread else w)',
        replace='w)',
        defect="who is not told from the best is decided by the beats' band alone, which knows nothing of the flight: a design 2 % under the best is left out where two readings of one design differ by more",
        suites=('test_evolve3::test_a_starts_best_is_read_once_more_and_what_a_reading_scatters_by_is_measured',), item="3D search"),
    Mutation(
        id='evolve3-the-half-step-batch-is-run-every-round',
        path='experiments/field/evolve3.py',
        find='if not try_ and AGAIN and self.round % AGAIN_EVERY == 0:',
        replace='if not try_ and AGAIN:',
        defect="the batch at half the step, which costs by its steps and not by its designs, is run in every round: eight designs a round at an eighth of the round's cost each time",
        suites=('test_evolve3::test_the_search_reads_a_lift_that_has_settled',), item="3D search"),
    Mutation(
        id='evolve3-pairs-that-read-alike-make-the-scatter-nought',
        path='experiments/field/evolve3.py',
        find='worth=max(each["worth"], SCATTER) if measured else SCATTER',
        replace='worth=each["worth"] if measured else SCATTER',
        defect='designs read again in batches that stop after as many beats read the same, the scatter comes out nought, and every leading group is its first design alone',
        suites=('test_evolve3::test_a_starts_best_is_read_once_more_and_what_a_reading_scatters_by_is_measured',), item="3D search"),
    Mutation(
        id='field-constants-an-f-string-only-a-newer-python-reads-is-let-through',
        path='tools/field_constants.py',
        find='            if quote in open_:',
        replace='            if False:',
        defect='a line that Python 3.11 on the hosted runner cannot read passes every local check: the 3D job stops at its first step after the push',
        suites=('test_field_constants',), item="3D search"),
    Mutation(
        id='flow3-a-machine-let-go-starts-owing-nothing',
        path='experiments/field/flow3.h',
        find='B[B_OWED + c] = q[4 + c] * ((since > 1.5f ? B[B_OWED + c] - took : B[B_OWED + c]) +',
        replace='B[B_OWED + c] = q[4 + c] * ((since > 1.5f ? B[B_OWED + c] - took : 0.0f) +',
        defect="a machine let go in mid stroke keeps its wings' momentum of that moment: the alcid start went off at 0.23 m/s in its first free beat and its drives spent the flight on that",
        suites=('test_turn3::test_a_machine_let_go_in_mid_stroke_keeps_none_of_its_wings_momentum',), item="3D search"),
    Mutation(
        id='flow3-a-machine-let-go-starts-owing-no-turn',
        path='experiments/field/flow3.h',
        find='B[B_OWED_TURN + c] = q[12 + c] * ((since > 1.5f ? B[B_OWED_TURN + c] - took : B[B_OWED_TURN + c]) + fr[c]);',
        replace='B[B_OWED_TURN + c] = q[12 + c] * ((since > 1.5f ? B[B_OWED_TURN + c] - took : 0.0f) + fr[c]);',
        defect="a machine let go in mid stroke keeps its wings' moment of momentum of that moment and pitches by it from its first free beat",
        suites=('test_turn3::test_a_machine_let_go_in_mid_stroke_keeps_none_of_its_wings_momentum',), item="3D search"),
    Mutation(
        id='machine3-what-the-wings-have-is-not-put-to-the-body',
        path='experiments/field/machine3.py',
        find="        if owed:                                                    # one copy's share",
        replace="        if False:                                                   # one copy's share",
        defect="the body is let go owing nothing whatever is asked: the whole machine keeps its wings' momentum",
        suites=('test_turn3::test_a_machine_let_go_in_mid_stroke_keeps_none_of_its_wings_momentum',), item="3D search"),
    Mutation(
        id='flow3-a-free-machines-flaps-go-no-narrower-than-wider',
        path='experiments/field/flow3.h',
        find='            B[B_ASK_WIDER] = kept_between(q[31] + q[24] * (now[2] - q[26]), q[34], q[29]);',
        replace='            B[B_ASK_WIDER] = kept_in(q[31] + q[24] * (now[2] - q[26]), q[29]);',
        defect="a machine that lifts twice its weight cannot narrow its flaps to where it carries itself: 113 of round 0's 176 designs flew with them at the end of their reach and rose throughout",
        suites=('test_turn3::test_a_free_machines_flaps_go_no_narrower_than_it_is_told_they_may',), item="3D search"),
    Mutation(
        id='machine3-the-narrowest-flap-is-not-passed-on',
        path='experiments/field/machine3.py',
        find='trim[1], trim[0], beat, -most[1] if least is None else least, roll',
        replace='trim[1], trim[0], beat, -most[1], roll',
        defect="the narrowest a machine's flaps may go is as far as they may go wider whatever is asked",
        suites=('test_turn3::test_a_free_machines_flaps_go_no_narrower_than_it_is_told_they_may',), item="3D search"),
    Mutation(
        id='trial3-a-flight-is-weighed-by-a-drift-that-does-not-repeat',
        path='experiments/field/trial3.py',
        find='        q["steer"] = sent(v, F["send"] * R.T[d] * dt, weighed=False) if q["aloft"] >= 1.0 else None',
        replace='        q["steer"] = sent(v, F["send"] * R.T[d] * dt) if q["aloft"] >= 1.0 else None',
        defect="the flight's number is weighed by where in its swing the machine was sent: the same start read twice differs by up to 2.2 times",
        suites=('test_turn3::test_a_machine_is_let_go_where_it_is_in_trim_and_read_by_what_the_telling_did',), item="3D search"),
    Mutation(
        id='trial3-a-machine-is-let-go-a-jump-from-its-trim',
        path='experiments/field/trial3.py',
        find='tried[d] + (out[d]["trim"][1] - tried[d]) * j / 8))',
        replace='tried[d] * (1 - j / 8)))',
        defect='the flaps go back to where they began before the machine is let go, and jump to its trim at that step: a third narrower all at once, for most',
        suites=('test_turn3::test_a_machine_is_let_go_where_it_is_in_trim_and_read_by_what_the_telling_did',), item="3D search"),
    Mutation(
        id='trial3-a-flown-machines-flaps-go-no-narrower-than-wider',
        path='experiments/field/trial3.py',
        find='trim=trim, beat=float(R.T[d]), least=F["least"])',
        replace='trim=trim, beat=float(R.T[d]))',
        defect="a flown machine's flaps stop three tenths narrower, short of where most carry themselves",
        suites=('test_turn3::test_a_machine_is_let_go_where_it_is_in_trim_and_read_by_what_the_telling_did',), item="3D search"),
    Mutation(
        id='trial3-what-a-widening-lifts-is-read-a-tenth-wider-than-the-hover',
        path='experiments/field/trial3.py',
        find='        tried[d] = float(min(want if abs(want) >= F["more"] else np.copysign(F["more"], want if want != 0 else 1.0), F["most"][1]))',
        replace='        tried[d] = F["more"]',
        defect='what a widening lifts is read a tenth wider than a hover at twice the weight, and carried to three tenths narrower by a straight line',
        suites=('test_turn3::test_a_machine_is_let_go_where_it_is_in_trim_and_read_by_what_the_telling_did',), item="3D search"),
    Mutation(
        id='flow3-a-roll-is-held-the-wrong-way-round',
        path='experiments/field/flow3.h',
        find='B[B_ASK_APART] = kept_in(q[35] * (now[3] + dot(want, beside)) + q[36] * rolls, q[39]);',
        replace='B[B_ASK_APART] = kept_in(q[35] * (now[3] - dot(want, beside)) + q[36] * rolls, q[39]);',
        defect='the roll a machine wants is taken for the lean to the side it wants, not minus it: sent to one side it leans to the other',
        suites=('test_turn3::test_a_machine_free_about_every_axis_is_held_by_which_way_its_up_points',), item="3D search"),
    Mutation(
        id='flow3-a-machine-with-no-hold-on-its-roll-is-told-apart-all-the-same',
        path='experiments/field/flow3.h',
        find='    if (q[39] > 0.0f) B[B_WIDER_APART] += q[27] * (B[B_ASK_APART] - B[B_WIDER_APART]);',
        replace='    B[B_WIDER_APART] += q[27] * (B[B_ASK_APART] - B[B_WIDER_APART]);',
        defect='a machine with no hold on its roll has what its sides were told apart by hand taken from it',
        suites=('test_turn3::test_a_machine_free_about_every_axis_is_held_by_which_way_its_up_points',), item="3D search"),
    Mutation(
        id='flow3-a-machine-that-has-turned-is-steered-as-if-it-had-not',
        path='experiments/field/flow3.h',
        find='    V3 heads = fl > 1e-6f ? (1.0f / fl) * flat : ahead, beside = cross(up, heads);',
        replace='    V3 heads = ahead, beside = cross(up, heads);',
        defect='pitch and roll are read by the way the machine headed when it was built, whichever way it heads now',
        suites=('test_turn3::test_a_machine_free_about_every_axis_is_held_by_which_way_its_up_points',), item="3D search"),
    Mutation(
        id='flow3-a-leaning-bodys-moments-are-taken-about-the-boxs-axes',
        path='experiments/field/flow3.h',
        find='HD V3 leant(const float* q, V3 x) { float c = cosf(q[40]), s = sinf(q[40]); return v3(c * x.x - s * x.z, x.y, s * x.x + c * x.z); }',
        replace='HD V3 leant(const float* q, V3 x) { return x; }',
        defect="the body's own moments of inertia are taken about the box's axes though the body leans",
        suites=('test_turn3::test_a_machine_built_whole_and_free_about_every_axis_keeps_its_moment_of_momentum',), item="3D search"),
    Mutation(
        id='evaluate3-a-bodys-lean-in-degrees-is-taken-for-radians',
        path='experiments/field/evaluate3.py',
        find='weight=w, owed=owed, lean=float(np.radians(D.lean)), ground=',
        replace='weight=w, owed=owed, lean=float(D.lean), ground=',
        defect="the body's lean, kept in degrees, is passed on as radians (as `Run.free` did with it until 2026-12-29)",
        suites=('test_turn3::test_a_machine_built_whole_and_free_about_every_axis_keeps_its_moment_of_momentum',), item="3D search"),
    Mutation(
        id='evaluate3-a-roll-is-read-the-other-way-round',
        path='experiments/field/evaluate3.py',
        find='np.arctan2(-e[1], e[2]), np.arctan2(heads @ side, heads @ ahead)',
        replace='np.arctan2(e[1], e[2]), np.arctan2(heads @ side, heads @ ahead)',
        defect="a look's roll is read with the other sign than `steer` holds it by",
        suites=('test_turn3::test_a_machine_free_about_every_axis_is_held_by_which_way_its_up_points',), item="3D search"),
    Mutation(
        id='trial3-a-whole-machines-roll-is-held-the-wrong-way',
        path='experiments/field/trial3.py',
        find='ko, kq = -q["inertia_roll"] * w * w / q["rolls"], -2 * q["inertia_roll"] * w / q["rolls"]',
        replace='ko, kq = q["inertia_roll"] * w * w / q["rolls"], 2 * q["inertia_roll"] * w / q["rolls"]',
        defect="the roll's gains have the sign that drives a roll on instead of back",
        suites=('test_turn3::test_a_machine_built_whole_flies_free_about_every_axis_and_goes_to_the_side_it_is_sent',), item="3D search"),
    Mutation(
        id='trial3-a-machine-with-no-hold-on-its-roll-is-let-go',
        path='experiments/field/trial3.py',
        find='q["holds"] = bool(q["pitches"] and q["rolled"] >= F["sure"])',
        replace='q["holds"] = bool(q["pitches"])',
        defect='a machine built whole is let go about every axis with no hold on its roll',
        suites=('test_turn3::test_a_machine_built_whole_flies_free_about_every_axis_and_goes_to_the_side_it_is_sent',), item="3D search"),
    Mutation(
        id='trial3-a-design-that-fell-built-whole-is-aloft-as-its-half-was',
        path='experiments/field/worth3.py',
        find='                q["aloft"] = min(q["aloft"], q["whole"]["aloft"])',
        replace='                q["aloft"] = q["aloft"]',
        defect='a design that fell when it was flown built whole counts as aloft as long as its half against a mirror was',
        suites=('test_evolve3::test_a_swimmer_that_takes_no_notice_reads_nothing_and_one_that_is_told_does',), item="3D search"),
    Mutation(
        id='trial3-a-sided-design-with-no-side-to-tell-is-not-counted-there',
        path='experiments/field/worth3.py',
        find='        if q.get("aloft") is not None:                              # counts by the side it went to',
        replace='        if q.get("side") is not None:                              # counts by the side it went to',
        defect='a design with two sides that fell, or has no hold on its roll, is not counted for the side it could not go to',
        suites=('test_evolve3::test_a_swimmer_that_takes_no_notice_reads_nothing_and_one_that_is_told_does',), item="3D search"),
    Mutation(
        id='trial3-a-batch-with-no-machine-to-run-whole-builds-an-empty-run',
        path='experiments/field/trial3.py',
        find='if len(some) > 1 else [some] if some else []',
        replace='if len(some) > 1 else [some]',
        defect='a batch of which no machine is run built whole builds a run of no machines, which stops the trial',
        suites=('test_evolve3::test_a_swimmer_that_takes_no_notice_reads_nothing_and_one_that_is_told_does',), item="3D search"),
    Mutation(
        id='flow3-a-sheet-on-the-floor-is-not-slowed-along-it',
        path='experiments/field/flow3.h',
        find='lose = H.grip * up, keep',
        replace='lose = 0.0f * up, keep',
        defect="the floor holds nothing of a sheet's point along itself",
        suites=('test_land3::test_a_sheet_flown_into_the_floor_stands_on_it_and_the_floor_is_not_counted_to_it',), item="3D search"),
    Mutation(
        id='flow3-the-floors-push-on-a-sheet-is-counted-to-the-sheet',
        path='experiments/field/flow3.h',
        find='addl(out + 11, (i64)(m * (was.x - S0[3 * SN + n]) * QF)); addl(out + 12, (i64)(m * (was.y - S0[4 * SN + n]) * QF)); addl(out + 13, (i64)(m * (was.z - S0[5 * SN + n]) * QF));',
        replace='addl(out + 11, (i64)(m * (v.x - S0[3 * SN + n]) * QF)); addl(out + 12, (i64)(m * (v.y - S0[4 * SN + n]) * QF)); addl(out + 13, (i64)(m * (v.z - S0[5 * SN + n]) * QF));',
        defect='what the floor gives a sheet is counted as what the sheet gained, so its body is charged for it',
        suites=('test_land3::test_a_sheet_flown_into_the_floor_stands_on_it_and_the_floor_is_not_counted_to_it', 'test_land3::test_a_machine_whose_sheet_presses_on_the_floor_gains_only_what_its_weight_and_the_floor_give',), item="3D search"),
    Mutation(
        id='flow3-the-body-never-sticks-to-the-floor',
        path='experiments/field/flow3.h',
        find='sticks = J[2] > 0.0 && J[0] * J[0] + J[1] * J[1] <= (double)q[42] * q[42] * J[2] * J[2];',
        replace='sticks = 0;',
        defect='a body on the floor always slides, however the grip holds',
        suites=('test_land3::test_a_body_on_a_slope_holds_or_slides_or_rolls_by_coulombs_law',), item="3D search"),
    Mutation(
        id='flow3-a-body-under-the-floor-is-thrown-out',
        path='experiments/field/flow3.h',
        find='want = low < 0.0 ? 0.0 : -low;',
        replace='want = low < 0.0 ? -0.2 * low : -low;',
        defect='a body that is under the floor is brought out of it by a speed, which stays with it once it is out',
        suites=('test_land3::test_a_body_on_the_floor_is_borne_and_lands_without_bouncing',), item="3D search"),
    Mutation(
        id='flow3-what-the-floor-bore-of-the-body-is-not-told',
        path='experiments/field/flow3.h',
        find='B[B_BORE] = (float)J[2]; B[B_BORE_ALL] += (float)J[2];',
        replace='B[B_BORE] = 0.0f; B[B_BORE_ALL] += (float)J[2];',
        defect='what the floor bore of the body is told as nothing',
        suites=('test_land3::test_a_body_on_the_floor_is_borne_and_lands_without_bouncing',), item="3D search"),
    Mutation(
        id='flow3-drives-take-no-notice-of-when-they-wake',
        path='experiments/field/flow3.h',
        find='HD float since(const float* B, float t) { return t - B[B_WAKE]; }',
        replace='HD float since(const float* B, float t) { return t; }',
        defect="a machine's drives beat from the run's first step whatever it is told of when they wake",
        suites=('test_land3::test_drives_asleep_stand_as_built_and_wake_as_from_the_first_step',), item="3D search"),
    Mutation(
        id='machine3-what-the-floor-gave-a-sheet-is-read-unscaled',
        path='experiments/field/machine3.py',
        find='o[..., [0, 1, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19]] /= 1099511627776.0',
        replace='o[..., [0, 1, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16]] /= 1099511627776.0',
        defect="what a floor gave a sheet is read in the kernel's fixed point, not in momentum",
        suites=('test_land3::test_a_sheet_flown_into_the_floor_stands_on_it_and_the_floor_is_not_counted_to_it',), item="3D search"),
    Mutation(
        id='machine3-a-halted-machine-keeps-its-bodys-speed',
        path='experiments/field/machine3.py',
        find='        B[design, B_VEL:B_VEL + 3], B[design, B_OWED:B_OWED + 3], B[design, B_RATE:B_OWED_TURN + 3] = 0.0, 0.0, 0.0\n        self.b.put(self.bodies, B)\n        S = np.array(self.b.get(self.S[self.cur]))',
        replace='        B[design, B_OWED:B_OWED + 3], B[design, B_RATE:B_OWED_TURN + 3] = 0.0, 0.0\n        self.b.put(self.bodies, B)\n        S = np.array(self.b.get(self.S[self.cur]))',
        defect='stopping a machine to bring it to rest leaves its body going',
        suites=('test_land3::test_a_machine_brought_to_rest_by_stopping_it_stays_at_rest_when_let_be',), item="3D search"),
    Mutation(
        id='trial3-a-scattered-reading-is-told-by-its-mean',
        path='experiments/field/settle3.py',
        find='return float(mean - stats.t.ppf(0.95, len(y) - d - 1) * error)',
        replace='return float(mean)',
        defect='a reading whose beats scatter counts as its mean, with nothing taken off for how little is known of it',
        suites=('test_evolve3::test_the_lift_that_is_told_is_the_lower_of_the_last_beats_and_those_before',), item="3D search"),
    Mutation(
        id='observe3-a-change-that-adds-and-reads-the-same-is-taken',
        path='experiments/field/observe3.py',
        find='c["same"] = bool(sure is not None and c["way"] == "less" and w is not None',
        replace='c["same"] = bool(sure is not None and w is not None',
        defect='a change that adds material and cannot be told from the design is taken, as only one that takes material away may be',
        suites=('test_observe3::test_the_places_of_a_round_go_to_the_sources_whose_changes_read_better',), item="3D search"),
    Mutation(
        id='evolve3-a-moved-name-is-reached-through-the-module-it-left',
        path='experiments/field/evolve3.py',
        find='            worth3.five(r)',
        replace='            t3.five(r)',
        defect='a name is reached through a module that only took it in: two ways to one thing, and one of them is left behind when it moves',
        suites=('test_field_constants',), item="3D search"),
    Mutation(
        id='machine3-a-sheet-flaps-about-a-line-squared-to-its-axis-near-the-root',
        path='experiments/field/machine3.py',
        find='        e2 = _unit(X[r, -1] - X[r, 0])                              # the chord where the held rows end: the line it is joined on by, and flaps about\n        out = at(self.n1 - 1) - at(0)                               # from its root to its tip\n        return at(0), _unit(out - (out @ e2) * e2), e2',
        replace='        e1 = _unit(at(r) - at(0))\n        n = _unit(np.cross(X[r, -1] - X[r, 0], e1))\n        return at(0), e1, np.cross(e1, n)',
        defect="a sheet flaps about a line squared to the way its axis runs over its first rows: a hawkmoth's stroke plane stands 33 degrees from the level where its source has 18",
        suites=('test_field_constants',), item="3D search"),
    Mutation(
        id='flow3-a-bodys-number-reached-by-a-bare-number',
        path='experiments/field/flow3.h',
        find='HD float since(const float* B, float t) { return t - B[B_WAKE]; }',
        replace='HD float since(const float* B, float t) { return t - B[145]; }',
        defect="a body's number is reached by its bare place again, where the layout and its user can be changed apart",
        suites=('test_field_constants',), item="3D search"),
    Mutation(
        id='trial3-a-record-of-a-reading-leaves-out-the-switches',
        path='experiments/field/record3.py',
        find='    out = dict(cells=float(cells), contact=CONTACT, switches=switches(b))',
        replace='    out = dict(cells=float(cells), contact=CONTACT)',
        defect='a result does not say which switches were set from outside when it was read: two rows read under different switches look alike',
        suites=('test_field_constants',), item="3D search"),
    Mutation(
        id='design3-drives-set-for-another-table-are-used',
        path='experiments/field/design3.py',
        find='    if "root" in r and r.get("of") != of(name):',
        replace='    if "root" in r and False:',
        defect='a start whose table was changed still goes by the drives that were set in the flow for the old one, and nothing says so',
        suites=('test_field_constants',), item="3D search"),
    Mutation(
        id='flow3-a-sheets-moment-of-momentum-is-counted-by-its-forces-alone',
        path='experiments/field/flow3.h',
        find='V3 l = m * (cross(now - mid, was) - cross(old - mid, v3(S0[3 * SN + n], S0[4 * SN + n], S0[5 * SN + n])));',
        replace='V3 l = m * cross(now - mid, was - v3(S0[3 * SN + n], S0[4 * SN + n], S0[5 * SN + n]));',
        defect="the body is given what the sheets' forces turn and not what the sheets' own step adds to their moment of momentum: with no fluid the whole machine comes by moment of momentum about its up",
        suites=('test_turn3::test_a_machine_built_whole_and_free_about_every_axis_keeps_its_moment_of_momentum',), item="3D search"),
    Mutation(
        id='evolve3-a-rise-within-the-readings-scatter-counts-as-a-rise',
        path='experiments/field/evolve3.py',
        find='        if w > held * math.exp(2.0 * spread):\n            held, rises, last = w, rises + 1, r',
        replace='        if w > held:\n            held, rises, last = w, rises + 1, r',
        defect='a best that is higher by less than two readings of one design differ by counts as a gain, and a search that only reads its noise is never ended',
        suites=('test_evolve3::test_a_search_ends_when_no_start_gains_beyond_what_readings_differ_by',), item="3D search"),
    Mutation(
        id='evolve3-a-search-is-ended-by-the-plain-share-of-rounds-that-rose',
        path='experiments/field/evolve3.py',
        find='often = float(beta.ppf(low, rises + 1, before - rises + 1))',
        replace='often = (rises + 1.0) / (before + 2.0)',
        defect='how often a search rises is taken as the share of rounds that rose, with nothing for how few they are: a search that still rises is ended wrongly far more often than one time in twenty',
        suites=('test_evolve3::test_a_search_ends_when_no_start_gains_beyond_what_readings_differ_by',), item="3D search"),
    Mutation(
        id='machine3-a-layout-number-typed-again',
        path='experiments/field/machine3.py',
        find='SN, SF, SS, SE = layout3.take("flow3.h", "SN", "SF", "SS", "SE")',
        replace='SN, SF, SS, SE = 256, 41, 6, 24',
        defect="a number of the kernels' layout is typed in a module again, where the header and the module can be changed apart",
        suites=('test_field_constants',), item="3D search"),
    Mutation(
        id='trial3-a-jump-counts-as-going-over-the-ground',
        path='experiments/field/trial3.py',
        find='    on = np.array([bool((sheets[(t > a) & (t <= c)] > 0.0).any()) for a, c in zip(edges[:-1], edges[1:])])\n    each = np.diff(at_edge, axis=0) * on[:, None] / np.diff(edges)[:, None]\n    return (np.diff(at_edge, axis=0)[on].sum(0)',
        replace='    on = np.array([bool((sheets[(t > a) & (t <= c)] > 0.0).any()) for a, c in zip(edges[:-1], edges[1:])])\n    each = np.diff(at_edge, axis=0) * on[:, None] / np.diff(edges)[:, None]\n    return (np.diff(at_edge, axis=0).sum(0)',
        defect='what a machine covers in the air counts as walking: a machine thrown off the floor by its wings is paid for the throw',
        suites=('test_land3::test_a_stride_with_no_limb_down_is_a_jump_and_counts_nothing',), item="3D search"),
    Mutation(
        id='trial3-a-machine-that-went-with-its-sending-is-turned-round-too',
        path='experiments/field/trial3.py',
        find='all(q[w] is not None and q[w] < 0.0 for w in ways)',
        replace='all(q[w] is not None for w in ways)',
        defect='every machine that holds its pitch by its fore and aft is flown again with its lean turned round, and the ones that were right are left going backwards',
        suites=('test_land3::test_a_machine_that_went_against_every_way_it_was_sent_is_flown_again',), item="3D search"),
    Mutation(
        id='surf3-the-gas-pressure-holds-at-the-links-of-a-node-that-weighs-whole',
        path='experiments/field/surf3.h',
        find='            f[q] = (1.0f + on) * (E[q] + E[26 - q]) - back_;',
        replace='            f[q] = (E[q] + E[26 - q]) - back_;',
        defect='every surface node holds up the water under it as if it were full: a tank reads half a node deeper than its water stands, and rings',
        suites=('test_surf3::test_a_blob_falls_at_g_and_a_tank_stands_where_its_water_is',), item="3D search"),
    Mutation(
        id='trial3-the-halves-stay-as-written-whatever-rows-are-read',
        path='experiments/field/worth3.py',
        find='    if BY_ROWS:\n        NOW.update(scales(rows))\n',
        replace='    if False:\n        NOW.update(scales(rows))\n',
        defect='what a number counts half at is never set from the rows a search has read',
        suites=('test_evolve3::test_what_a_number_counts_half_at_comes_from_the_rows_read',), item="3D search"),
    Mutation(
        id='trial3-a-half-is-the-rows-greatest-not-their-median',
        path='experiments/field/worth3.py',
        find='            out[k] = float(np.median(v))\n',
        replace='            out[k] = float(np.max(v))\n',
        defect='a number counts half at the most any row has of it, so that every design stands under a half',
        suites=('test_evolve3::test_what_a_number_counts_half_at_comes_from_the_rows_read',), item="3D search"),
    Mutation(
        id='evolve3-a-rounds-rows-keep-the-worth-of-the-halves-before-them',
        path='experiments/field/evolve3.py',
        find='        self.scales[str(self.round)] = self.rescale(Q)',
        replace='        self.scales[str(self.round)] = dict(worth3.NOW)',
        defect="a round's rows are written and learnt from with worths by halves that do not know them",
        suites=('test_evolve3::test_what_a_number_counts_half_at_comes_from_the_rows_read',), item="3D search"),
    Mutation(
        id='flow3-sheets-ahead-and-behind-are-not-told-apart',
        path='experiments/field/flow3.h',
        find='return B[B_WIDER] + H.side * B[B_WIDER_APART] + H.fore * B[B_WIDER_FORE]; }',
        replace='return B[B_WIDER] + H.side * B[B_WIDER_APART]; }',
        defect="what a machine's fore and aft are told apart reaches no sheet",
        suites=('test_land3::test_sheets_ahead_and_behind_told_apart_flap_wider_and_narrower',), item="3D search"),
    Mutation(
        id='flow3-a-pitch-held-by-fore-and-aft-is-asked-of-the-shift',
        path='experiments/field/flow3.h',
        find='if (q[46] > 0.0f) { B[B_ASK_SHIFT] = kept_in(q[32], q[28]); B[B_ASK_FORE] = kept_in(pitching, q[46]); }',
        replace='if (false) { B[B_ASK_SHIFT] = kept_in(q[32], q[28]); B[B_ASK_FORE] = kept_in(pitching, q[46]); }',
        defect="a machine that holds its pitch by its fore and aft told apart shifts its flaps' middle instead",
        suites=('test_turn3::test_a_machine_free_about_every_axis_is_held_by_which_way_its_up_points',), item="3D search"),
    Mutation(
        id='deaf3-machines-built-whole-need-not-have-been-read',
        path='experiments/field/deaf3.py',
        find='    if any("side" in r for r in rows) and not all(whole):',
        replace='    if False:',
        defect='the deaf check passes though no machine built whole flew or swam: nothing was judged of them',
        suites=('test_evolve3::test_a_swimmer_that_takes_no_notice_reads_nothing_and_one_that_is_told_does',), item="3D search"),
    Mutation(
        id='evolve3-rows-with-no-machine-built-whole-are-ranked-with-the-rest',
        path='experiments/field/evolve3.py',
        find=' or r.get("whole", False) != (WHOLE if STEER else False)',
        replace='',
        defect='rows read with no machine built whole are ranked with rows whose worth counts a side and a turn',
        suites=('test_evolve3::test_a_swimmer_that_takes_no_notice_reads_nothing_and_one_that_is_told_does',), item="3D search"),
    Mutation(
        id='evolve3-where-a-tried-change-lay-is-not-kept',
        path='experiments/field/evolve3.py',
        find='        if tried:                                                   # beside the rows',
        replace='        if False:                                                   # beside the rows',
        defect="the search keeps what each change of shape read and not where it lay: a round's shape step cannot be drawn",
        suites=('test_evolve3::test_a_start_carries_the_shape_the_flow_kept_and_its_rows_say_which',), item="3D search"),
    Mutation(
        id='draw-grown-a-search-is-drawn-from-the-shape-after-the-step',
        path='experiments/field/draw_grown.py',
        find='before=k.shapes[at - 1 if r["took"] else at], after=k.shapes[at],',
        replace='before=k.shapes[at], after=k.shapes[at],',
        defect="the picture of a search's shape step takes the shape the step left for the one it found: no kept change shows",
        suites=('test_evolve3::test_a_start_carries_the_shape_the_flow_kept_and_its_rows_say_which',), item="3D search"),
    Mutation(
        id='trial3-a-force-near-nought-is-held-to-itself',
        path='experiments/field/settle3.py',
        find='    for bar in (None, scale) if scale else (None,):',
        replace='    for bar in (None,):',
        defect='a lift near nought is asked to stand still within a twentieth of itself and never settles: a machine that lifts a fourteenth of its weight has no reading, which is not a low one',
        suites=('test_evolve3::test_the_search_reads_a_lift_that_has_settled',), item="3D search"),
    Mutation(
        id='trial3-the-weight-is-asked-before-the-mean',
        path='experiments/field/settle3.py',
        find='    for bar in (None, scale) if scale else (None,):',
        replace='    for bar in (scale, None) if scale else (None,):',
        defect="a force under the weight is cut where the weight's bar lets it, a beat or more before its own mean would: 24 of round 0's 296 settled forces read otherwise, most of them higher",
        suites=('test_evolve3::test_the_search_reads_a_lift_that_has_settled',), item="3D search"),
    Mutation(
        id='whole3-the-image-twists-the-way-its-original-does',
        path='experiments/field/whole3.py',
        find='    q.P[m3.ACT + 10:m3.ACT + 15] *= -1.0\n',
        replace='',
        defect="the other side's twisting muscles keep their sign in the mirror: the two wings twist the same way round and the machine is not its own image",
        suites=('test_turn3::test_a_machine_built_whole_is_its_own_mirror_image',), item="3D search"),
    Mutation(
        id='whole3-the-image-leads-the-way-its-original-does',
        path='experiments/field/whole3.py',
        find='q.H.lead[k] = -sh.H.lead[k]',
        replace='q.H.lead[k] = sh.H.lead[k]',
        defect="the other side's root leads with the same sign in the mirror: one wing pitches up where the other pitches down",
        suites=('test_turn3::test_a_machine_built_whole_is_its_own_mirror_image',), item="3D search"),
    Mutation(
        id='whole3-the-image-turns-about-the-wrong-line-of-its-chord',
        path='experiments/field/whole3.py',
        find='    q.axis = 1.0 - sh.axis\n',
        replace='',
        defect="the other side's root turns about a line as far from its trailing edge as the first side's is from its leading edge",
        suites=('test_turn3::test_a_machine_built_whole_is_its_own_mirror_image',), item="3D search"),
    Mutation(
        id='whole3-a-tail-across-the-mirror-counts-half',
        path='experiments/field/whole3.py',
        find='            a.H.share, a.H.side = 1.0, 0.0',
        replace='            a.H.side = 0.0',
        defect='a sheet that stood on both sides of the mirror gives half of what its markers give in a box with no mirror',
        suites=('test_turn3::test_a_tail_is_taken_once_and_what_has_no_sides_is_not_built',), item="3D search"),
    Mutation(
        id='whole3-the-other-half-of-the-body-faces-inward',
        path='experiments/field/whole3.py',
        find='        left[[1, 5]] *= -1.0 ',
        replace='        left[[1]] *= -1.0 ',
        defect="the body's other half is mirrored in its places and not in its normals",
        suites=('test_turn3::test_a_whole_machine_pushes_as_its_half_and_its_image_do',), item="3D search"),
    Mutation(
        id='trial3-roll-and-yaw-are-read-of-one-telling-not-of-the-pair',
        path='experiments/field/trial3.py',
        find='    odd, both = 0.5 * (plus - minus), 0.5 * (plus + minus)',
        replace='    odd, both = plus, 0.5 * (plus + minus)',
        defect='what a machine does whatever it is told (its own lean, a flow that has lost its symmetry) is counted as its answer to the telling',
        suites=('test_turn3::test_roll_and_yaw_count_only_as_far_as_the_telling_made_them',), item="3D search"),
    Mutation(
        id='trial3-a-turn-no-greater-than-the-null-counts-as-an-answer',
        path='experiments/field/trial3.py',
        find='>= FLOWN["sure"] * other) if stands else None)',
        replace='>= 0.0 * other) if stands else None)',
        defect='a roll or yaw no greater than what the machine told nothing shows is said to answer the telling',
        suites=('test_turn3::test_roll_and_yaw_count_only_as_far_as_the_telling_made_them',), item="3D search"),
    Mutation(
        id='trial3-a-turn-that-has-not-settled-reads-nothing-instead-of-none',
        path='experiments/field/trial3.py',
        find='    return dict(moment=value.tolist() if stands else None,',
        replace='    return dict(moment=value.tolist() if stands else [0.0, 0.0],',
        defect='could not measure and measured zero share a value: a reading that has not settled is a turn of nothing',
        suites=('test_turn3::test_roll_and_yaw_count_only_as_far_as_the_telling_made_them',), item="3D search"),
    Mutation(
        id='trial3-the-arms-told-apart-do-not-start-from-one-state',
        path='experiments/field/trial3.py',
        find='            left[arm].back()\n',
        replace='',
        defect="each arm goes on from where the one before it stopped: the pair's difference holds what the machine did meanwhile",
        suites=('test_turn3::test_a_machine_told_nothing_apart_reads_nothing_to_the_last_bit',), item="3D search"),
    Mutation(
        id='cross3-a-machine-told-nothing-beats-all-the-same',
        path='experiments/field/cross3.py',
        find='(3.0 - 2.0 * x) * self.heed',
        replace='(3.0 - 2.0 * x)',
        defect='the run that is to show what a machine does with its drives still has them beating: the two runs are the same and every machine reads nothing',
        suites=('test_cross3::test_a_machine_that_is_told_nothing_neither_takes_off_nor_goes_in',), item="3D search"),
    Mutation(
        id='cross3-a-machine-that-never-met-the-water-is-given-a-reading',
        path='experiments/field/cross3.py',
        find='q["by"] = None if dry else by_itself(',
        replace='q["by"] = by_itself(',
        defect='a machine whose muscles stopped it before it touched the water reads about nothing for going in: could not measure and measured zero share a value',
        suites=('test_cross3::test_a_machine_that_is_told_nothing_neither_takes_off_nor_goes_in',), item="3D search"),
    Mutation(
        id='cross3-what-a-machine-does-with-its-drives-still-is-not-taken-off',
        path='experiments/field/cross3.py',
        find='own = x - x0 if way == "into" else max(x, 0.0) - max(x0, 0.0)',
        replace='own = x if way == "into" else max(x, 0.0)',
        defect='falling in, floating up and a change of posture are paid as crossing: a still machine dropped over the water goes in',
        suites=('test_cross3::test_what_a_machine_does_at_the_surface_is_what_it_does_beyond_falling_and_floating',), item="3D search"),
    Mutation(
        id='cross3-a-machine-is-paid-for-sinking-less-than-it-would',
        path='experiments/field/cross3.py',
        find='else max(x, 0.0) - max(x0, 0.0)',
        replace='else x - x0',
        defect='on the way up a run counts below nothing: a machine that sinks, but less than with its drives still, is paid for leaving the water',
        suites=('test_cross3::test_what_a_machine_does_at_the_surface_is_what_it_does_beyond_falling_and_floating',), item="3D search"),
    Mutation(
        id='cross3-height-alone-counts-with-the-sheets-still-in-the-water',
        path='experiments/field/cross3.py',
        find='return x if side >= 1.0 else min(x, most)',
        replace='return x',
        defect='how high the lowest point stands counts as the way out whatever share of the sheets is still under water (a DelFly read 0.55 with 0.85 of its sheets in, 2026-12-24)',
        suites=('test_cross3::test_what_a_machine_does_at_the_surface_is_what_it_does_beyond_falling_and_floating',), item="3D search"),
    Mutation(
        id='cross3-a-run-that-was-not-finite-is-read',
        path='experiments/field/cross3.py',
        find='if n < 2 or not all(q["fine"] for q in (*L[:a + n], *L0[:b + n])):',
        replace='if n < 2:',
        defect='a pair one of whose runs went wrong is read all the same',
        suites=('test_cross3::test_what_a_machine_does_at_the_surface_is_what_it_does_beyond_falling_and_floating',), item="3D search"),
    Mutation(
        id='cross3-the-state-kept-at-the-surface-is-not-the-runs',
        path='experiments/field/cross3.py',
        find='return Kept(run)',
        replace='return Kept(getattr(run, "log", run))',
        defect='the second run does not start where the first did: the difference of the two holds what the machine did meanwhile',
        suites=('test_cross3::test_a_run_brought_back_goes_on_as_it_went',), item="3D search"),
    Mutation(
        id='evolve3-the-still-machines-bar-is-held-against-a-number-that-is-nothing-by-construction',
        path='experiments/field/evolve3.py',
        find='r["s1"] = bool(all(q["height"] is not None and q["height"] <= 0.02 and',
        replace='r["s1"] = bool(all(q["leave"] is not None and q["leave"] <= 0.02 and',
        defect='S1 reads the paired number, which of a still machine is nothing whatever it did: the bar can no longer fail',
        suites=('test_evolve3::test_the_bars_of_the_surface_say_no_when_they_should',), item="3D search"),
    Mutation(
        id='evolve3-a-way-out-read-as-a-height-is-ranked-with-ones-read-against-the-null',
        path='experiments/field/evolve3.py',
        find=' or (q.get("leave") is not None and r.get("shore") != SHORED)',
        replace='',
        defect='rows whose sixth number was a height alone (before 2026-12-28) are ranked with rows whose sixth number is what the machine did beyond its still self',
        suites=('test_evolve3::test_a_swimmer_that_takes_no_notice_reads_nothing_and_one_that_is_told_does',), item="3D search"),
    Mutation(
        id='design3-the-solver-is-given-the-whole-room-round-a-patch',
        path='experiments/field/design3.py',
        find='out = (self.inside > 0) & beyond()',
        replace='out = beyond()',
        defect='a sheet that has not grown is given to the solver with all the room round it: the same wing on 2 to 3 times the markers, read 6 to 24 % off (hawkmoth, 12 cells)',
        suites=('test_observe3::test_a_sheet_has_room_to_grow_and_a_start_is_what_it_was',), item="3D search"),
    Mutation(
        id='design3-a-sheet-may-grow-into-another-sheet-or-through-a-mirror',
        path='experiments/field/design3.py',
        find='shut |= cKDTree(np.concatenate(others)).query(P)[0] < cKDTree(stuff[k]).query(P)[0]',
        replace='pass',
        defect="the room round a patch is open where another sheet, or the machine's own image, is nearer than the sheet itself: two sheets grow into each other",
        suites=('test_observe3::test_a_sheet_has_room_to_grow_and_a_start_is_what_it_was',), item="3D search"),
    Mutation(
        id='genome3-material-grows-where-the-room-is-closed',
        path='experiments/field/genome3.py',
        find='shut = np.minimum(q.inside, self.cap[i])',
        replace='shut = q.inside.copy()',
        defect="a design's own field puts material where the room is closed (in the body, past the root, in another sheet's place)",
        suites=('test_observe3::test_a_sheet_has_room_to_grow_and_a_start_is_what_it_was',), item="3D search"),
    Mutation(
        id='genome3-an-old-field-is-given-material-past-the-rim-it-was-cut-at',
        path='experiments/field/genome3.py',
        find='out = -np.abs(np.pad(',
        replace='out = np.abs(np.pad(',
        defect='a field written before there was room round the patch is carried on past the rim with its sign: a shape that was kept is a different machine when read again',
        suites=('test_observe3::test_a_sheet_has_room_to_grow_and_a_start_is_what_it_was',), item="3D search"),
    Mutation(
        id='design3-a-wing-grown-past-its-tip-beats-in-as-few-steps-as-a-start',
        path='experiments/field/design3.py',
        find=' / tip * getattr(D, "reach", 1.0)))',
        replace=' / tip))',
        defect='a wing that reaches further than its start is stepped as if it did not: its tip goes faster through the cells than the solver was checked at',
        suites=('test_observe3::test_material_grows_past_the_rim_of_a_starts_patch',), item="3D search"),
    Mutation(
        id='design3-what-grows-past-the-rim-is-as-heavy-and-stiff-as-the-rim',
        path='experiments/field/design3.py',
        find='np.exp(-d / FADE)[..., None]',
        replace='1.0',
        defect="material grown past a patch's rim takes the rim's own mass and stiffness however far out: ahead of a DelFly's rod it is 15 times the wing's",
        suites=('test_observe3::test_material_grows_past_the_rim_of_a_starts_patch',), item="3D search"),
    Mutation(
        id='observe3-material-is-added-where-it-hangs-on-nothing',
        path='experiments/field/observe3.py',
        find='loose = pick & ~np.isin(piece, np.unique(piece[on]))',
        replace='loose = pick & False',
        defect="a change adds material at places that touch none of the sheet's: `trim` then takes it away unseen and the change put to the flow is not the one that was picked",
        suites=('test_observe3::test_material_grows_past_the_rim_of_a_starts_patch',), item="3D search"),
    Mutation(
        id='observe3-what-a-marker-at-the-rim-reads-is-carried-on-unchanged-into-the-room',
        path='experiments/field/observe3.py',
        find='    return L * np.exp(-np.hypot(past(d3.U, um)[:, None], past(d3.V, vm)[None]) / FADES)',
        replace='    return L',
        defect='every place straight out from the best marker at the rim is as good as that marker: what grows past the rim is a strip one marker wide and as long as `reshape` allows',
        suites=('test_observe3::test_material_grows_past_the_rim_of_a_starts_patch',), item="3D search"),
    Mutation(
        id='observe3-a-start-grown-beside-others-is-sent-anothers-readings',
        path='experiments/field/observe3.py',
        find='            step(i, (T[k:k + n], [seen[k + j] for j in range(n)]))\n            k += n\n',
        replace='            step(i, (T[k:k + n], [seen[k + j] for j in range(n)]))\n',
        defect="of starts whose changes go through the flow together every one is sent the first one's readings: shapes are kept by what another machine did",
        suites=('test_observe3::test_the_places_of_a_round_go_to_the_sources_whose_changes_read_better',), item="3D search"),
    Mutation(
        id='observe3-a-control-by-lot-does-not-say-which-change-it-stands-beside',
        path='experiments/field/observe3.py',
        find='made.update(source=LOT, beside=at)',
        replace='made.update(source=LOT)',
        defect='the changes by lot are not tied to the changes by a reading they were made to match: no pair can be read',
        suites=('test_observe3::test_the_places_of_a_round_go_to_the_sources_whose_changes_read_better',), item="3D search"),
    Mutation(
        id='observe3-a-control-by-lot-goes-another-way-than-the-change-it-stands-beside',
        path='experiments/field/observe3.py',
        find='for k in own(i)), c["way"], c["share"], cells,',
        replace='for k in own(i)), "more", c["share"], cells,',
        defect='a change that takes material is held against a control that adds it: what differs in the pair is the way, not who chose the places',
        suites=('test_observe3::test_the_places_of_a_round_go_to_the_sources_whose_changes_read_better',), item="3D search"),
    Mutation(
        id='observe3-rounds-are-begun-past-the-time-given',
        path='experiments/field/observe3.py',
        find='        if until is not None and time.time() + 1.15 * took * len(D) > until:      # (``took``: seconds a design of the batch before; the first batch, the designs as they stand, is always run)',
        replace='        if False:',
        defect='a paid run of the shape step takes no notice of the time it was given: it goes on until the sandbox is shut, and what the last round read is lost',
        suites=('test_observe3::test_the_places_of_a_round_go_to_the_sources_whose_changes_read_better',), item="3D search"),
    Mutation(
        id='observe3-a-tie-with-its-control-counts-as-a-win-for-the-reading',
        path='experiments/field/observe3.py',
        find='                    v["wins"] += x > y\n',
        replace='                    v["wins"] += x >= y\n',
        defect='a pair in which both changes read the same (neither was seen, or both failed) is counted for the reading',
        suites=('test_observe3::test_the_places_of_a_round_go_to_the_sources_whose_changes_read_better',), item="3D search"),
    Mutation(
        id='observe3-a-pair-read-on-beats-that-had-not-stood-still-counts-as-settled',
        path='experiments/field/observe3.py',
        find='                    if q.get("settled") is True and a.get("settled") is True and m.get("settled") is True:',
        replace='                    if True:',
        defect='pairs whose readings were taken while the flow was still starting are counted with the ones that had settled: the count that was to be free of that is not',
        suites=('test_observe3::test_the_places_of_a_round_go_to_the_sources_whose_changes_read_better',), item="3D search"),
    Mutation(
        id='evolve3-a-round-with-nothing-left-to-draw-ends-the-run',
        path='experiments/field/evolve3.py',
        find=' for _ in range(k)]).reshape(k, self.n)',
        replace=' for _ in range(k)])',
        defect='asked for no draws (a round of two designs a start: the start and one control), the search adds its mean to a row of no numbers and ends there, as the rehearsal of the 48-cell check did on 2026-12-28',
        suites=('test_observe3::test_a_way_at_cosine_one_half_to_the_slope_finds_better_designs',), item="3D search"),
    Mutation(
        id='evolve3-a-start-with-no-searched-design-yet-ends-the-report',
        path='experiments/field/evolve3.py',
        find='        of = lambda v: (float(np.median(v)), max(v)) if v else None',
        replace='        of = lambda v: (float(np.median(v)), max(v))',
        defect='the report at the end of a run takes the best of no designs and ends in an error after the round was paid for: the rows are written, the summary is not',
        suites=('test_evolve3::test_designs_that_have_been_to_the_waters_surface_are_ranked_with_the_sixth_number',), item="3D search"),
    Mutation(
        id='evolve3-a-swim-made-once-more-is-taken-for-a-second-reading',
        path='experiments/field/evolve3.py',
        find='for q in k.Q if isinstance(q.get("again"), dict)]',
        replace='for q in k.Q if q.get("again")]',
        defect='a design whose swim was made once more with shorter steps (marked True by the trial) is read as one tried once more with half the step: the report at the end of a paid round ended in an error',
        suites=('test_evolve3::test_designs_that_have_been_to_the_waters_surface_are_ranked_with_the_sixth_number',), item="3D search"),
    Mutation(
        id='genome3-what-grows-in-the-room-is-stiffer-than-its-mass-allows',
        path='experiments/field/genome3.py',
        find='q.stiff[d3.beyond()] -= over(q, self.base.skins[k])[d3.beyond()]',
        replace='pass',
        defect='the rule that a lighter wing is a thinner one (stiffness with the cube of mass) does not hold in the room round the patch',
        suites=('test_evolve3::test_a_lighter_wing_is_a_thinner_one',), item="3D search"),
    Mutation(
        id='design3-a-sheet-with-no-points-across-ends-the-build-inside-a-minimum',
        path='experiments/field/design3.py',
        find='np.min(v, initial=1.0)',
        replace='np.min(v)',
        defect="a draw whose sheet has nothing left ends in numpy's minimum of an empty array instead of the error that the search mends before the trial",
        suites=('test_evolve3::test_a_draw_that_cannot_be_built_is_mended_before_the_trial',), item="3D search"),
    Mutation(
        id='surf3-what-a-moving-body-sends-into-the-water-is-not-booked',
        path='experiments/field/surf3.h',
        find='    lost -= (double)sums[20] / MF;',
        replace='',
        defect="the water a moving wall sends or takes each step is left out of the books: a body driven through the surface makes 0.8 % of the tank's water in 4,000 steps",
        suites=('test_surf3::test_a_body_that_moves_neither_makes_water_nor_takes_it',), item="3D search"),
    Mutation(
        id='surf3-the-slivers-at-a-bodys-outline-are-not-booked',
        path='experiments/field/surf3.h',
        find='lost += sliver - rest[2] - (double)(sums[6] - sums[5]) / MF;',
        replace='lost -= (double)(sums[6] - sums[5]) / MF;',
        defect="the water between a body's true outline and its whole cells is counted as there or not by where the body happens to stand: mass comes and goes as it moves",
        suites=('test_surf3::test_a_body_that_moves_neither_makes_water_nor_takes_it',), item="3D search"),
    Mutation(
        id='surf3-water-that-has-come-loose-hangs-where-it-is',
        path='experiments/field/surf3.h',
        find='{ to = S_DROP; change = 1; }',
        replace='{ }',
        defect='a node of water with no water beside it passes its mass to no one and stays in mid-air for good',
        suites=('test_surf3::test_water_that_has_come_loose_falls',), item="3D search"),
    Mutation(
        id='surf3-a-sum-over-neighbours-is-rounded-in-an-order-a-mirror-changes',
        path='experiments/field/surf3.h',
        find='R[k] = (s0[0] + s0[2]) + s0[1];',
        replace='R[k] = (s0[0] + s0[1]) + s0[2];',
        defect='half a tank against a mirror and the whole tank part in the last bit and then for good: the code, not the flow, seeds what a surface that is not stable does',
        suites=('test_surf3::test_half_a_tank_against_a_mirror_is_the_whole_tank',), item="3D search"),
    Mutation(
        id='surf3-what-turns-a-leaning-body-turns-it-the-other-way',
        path='experiments/field/surf3.h',
        find='T[13 + n] -= cut(a * tt[n]);',
        replace='T[13 + n] += cut(a * tt[n]);',
        defect='the moment of the water on a body has the wrong sign: a hull that leans is turned over, not righted',
        suites=('test_cross3::test_still_water_turns_a_body_that_leans_as_archimedes_has_it',), item="3D search"),
    Mutation(
        id='surf3-a-turning-bodys-wall-does-not-go-round',
        path='experiments/field/surf3.h',
        find='return whirls(b) ? v + cross(v3(b[10], b[11], b[12]), r) : v;',
        replace='return v;',
        defect="the wall of a body that turns is given the body's own velocity everywhere: the water is not taken round and does not hold a spinning ball back",
        suites=('test_cross3::test_a_ball_that_spins_is_held_back_as_stokes_has_it',), item="3D search"),
    Mutation(
        id='cross3-the-waters-moment-does-not-reach-the-body',
        path='experiments/field/cross3.h',
        find='wb[14 + c] = B[B_QUAT + c];',
        replace='',
        defect='a body in the sea is turned by its sheets and never by the water it stands in',
        suites=('test_cross3::test_still_water_turns_a_body_that_leans_as_archimedes_has_it',), item="3D search"),
    Mutation(
        id='cross3-a-body-let-go-spinning-keeps-what-the-water-took',
        path='experiments/field/cross3.h',
        find='keep[i < 3 ? 6 + i : 12 + i] = free[i] * (float)gave;',
        replace='keep[i < 3 ? 6 + i : 12 + i] = since < 0.5f ? 0.0f : free[i] * (float)gave;',
        defect="in the step in which a body is let go the water's impulse is not charged to it: momentum that the water has gained comes from nowhere",
        suites=('test_cross3::test_what_a_spinning_body_loses_the_water_has',), item="3D search"),
    Mutation(
        id='cross3-a-body-turns-as-if-it-were-a-ball',
        path='experiments/field/cross3.h',
        find='I0[i][j] += per * q[15 + k] * ek[i] * ek[j];',
        replace='I0[i][j] += i == k && j == k ? per * q[15 + k] : 0.0;',
        defect="the inertia of a body that has turned stays along the box's axes: a body that tumbles does not go as Euler has it",
        suites=('test_cross3::test_a_body_that_tumbles_goes_as_euler_has_it',), item="3D search"),
    Mutation(
        id="turn3-the-sheets-moment-is-not-taken-off",
        path="experiments/field/flow3.h",
        find="                g[3 + c] += B[B_OWED_TURN + c] + (double)acc[24 + c] / QF - ra[c];",
        replace="                g[3 + c] += B[B_OWED_TURN + c] + (double)acc[24 + c] / QF;",
        defect="a body that may turn is not told what its sheets will take of its moment of momentum in the step to come: it answers a step late, and a light one runs away",
        suites=("test_turn3::test_in_a_vacuum_what_the_wing_gains_the_body_loses",), item="3D flow"),
    Mutation(
        id="turn3-held-rows-do-not-turn-with-the-body",
        path="experiments/field/flow3.h",
        find="q = b + spun(attitude(B, q - b), v3(B[B_RATE], B[B_RATE + 1], B[B_RATE + 2])); }      // as the body will stand at the step's end",
        replace="}",
        defect="the body turns and its wings stay where they were: the rows that ride on it do not go round with it",
        suites=("test_turn3::test_a_plate_in_a_stream_turns_about_its_pivot_as_its_centre_of_pressure_has_it",), item="3D flow"),
    Mutation(
        id="evolve3-a-loose-tip-stays",
        path="experiments/field/genome3.py",
        find='            q.cap = self.cap[i]\n            trim(q)\n',
        replace='            q.cap = self.cap[i]\n',
        defect="a piece that a cut has parted from the machine stays in it and flies along, held by nothing",
        suites=("test_evolve3::test_openings_are_counted_and_loose_pieces_taken_away",), item="3D search"),
    Mutation(
        id="evolve3-the-model-sees-water-in-air",
        path="experiments/field/evolve3.py",
        find='if not b.startswith(("water" if c < 2 else "air", "surface", "steer"))] for c in range(5)]',
        replace='if not b.startswith("surface")] for c in range(5)]',
        defect="the model takes what is done in water for a cause of what happens in air",
        suites=("test_evolve3::test_the_models_slope_and_what_it_may_look_at",), item="3D search"),
    Mutation(
        id="evolve3-the-control-learns",
        path="experiments/field/evolve3.py",
        find='        first = Normal(self.G.n, self.cma.blocks)\n',
        replace='        first = self.cma\n',
        defect="the control is drawn from what the search has learned, so beating it says nothing",
        suites=("test_evolve3::test_the_control_learns_from_nothing",), item="3D search"),
    Mutation(
        id="evolve3-a-failed-one-counts-what-it-might-have-had",
        path="experiments/field/evolve3.py",
        find='(q.get("at_most") or 0.0) if "held" not in q else 0.0',
        replace='(q.get("at_most") or 0.0)',
        defect="a design that failed in the water is ranked by what it could have had at most",
        suites=("test_evolve3::test_a_design_without_hope_is_not_taken_to_the_water",), item="3D search"),
    Mutation(
        id="evolve3-a-round-cut-off-is-read",
        path="experiments/field/evolve3.py",
        find='            if q["round"] < self.round:\n',
        replace='            if q["round"] <= self.round:\n',
        defect="after a stop in the middle of a round its first designs are read and then made again",
        suites=("test_evolve3::test_it_goes_on_where_it_stood",), item="3D search"),
    Mutation(
        id="observe3-the-record-loses-a-tenth",
        path="experiments/field/observe3.py",
        find='            A["J"][p] += J; A["n"][p] += n;',
        replace='            A["J"][p] += 0.9 * J; A["n"][p] += n;',
        defect="what is recorded of each marker no longer adds up to the solver's own sums, and every map and estimate is made of it",
        suites=("test_observe3::test_the_record_adds_up_to_what_the_solver_added_up_itself",), item="3D search"),
    Mutation(
        id="observe3-watching-reads-the-sums-away",
        path="experiments/field/observe3.py",
        find='        get = B.b.get\n        js, xs, ns, S, out =',
        replace='        get = B.b.get\n        B.read()\n        js, xs, ns, S, out =',
        defect="the watch takes the solver's sums for itself, so a watched run scores otherwise than the same run unwatched",
        suites=("test_observe3::test_watching_changes_nothing",), item="3D search"),
    Mutation(
        id="observe3-the-three-count-alike",
        path="experiments/field/observe3.py",
        find='/ worth3.half(k)) ** -worth3.STEEP[k]) for i, k in enumerate(HELD)]',
        replace='/ worth3.half(k)) ** -1.0) for i, k in enumerate(HELD)]',
        defect="the estimate climbs a worth that is not the trial's: carrying half of itself counts half",
        suites=("test_observe3::test_the_three_numbers_are_the_trials_own",), item="3D search"),
    Mutation(
        id="observe3-the-local-law-forgets-the-speed",
        path="experiments/field/observe3.py",
        find='        g1, g2 = np.linalg.norm(v, axis=-1) * vn,',
        replace='        g1, g2 = np.linalg.norm(q["v"], axis=-1) * vn,',
        defect="a marker's load is foretold to go with its velocity across the sheet alone, not with its speed times that",
        suites=("test_observe3::test_no_change_is_foretold_as_none_and_a_made_up_law_is_found",), item="3D search"),
    Mutation(
        id="observe3-a-force-in-the-old-units",
        path="experiments/field/observe3.py",
        find='        force = float(np.linalg.norm(-J * S["mask"])) * S["copies"] * rho * dx ** 4 / dt ** 2\n',
        replace='        force = float(np.linalg.norm(-J * S["mask"])) * S["copies"] * rho * dx ** 4 / dt\n',
        defect="a faster beat is foretold to lift in proportion, not as its square",
        suites=("test_observe3::test_a_faster_beat_is_foretold_to_lift_as_its_square",), item="3D search"),
    Mutation(
        id="observe3-the-guided-draw-takes-a-side",
        path="experiments/field/evolve3.py",
        find='np.sqrt(share) * long * rng.normal(size=(k, 1)) * u / np.linalg.norm(u)',
        replace='np.sqrt(share) * long * np.abs(rng.normal(size=(k, 1))) * u / np.linalg.norm(u)',
        defect="every guided draw goes the way the estimate points, so an estimate that is wrong leads the search instead of costing it some spread",
        suites=("test_observe3::test_a_guided_draw_widens_along_its_way_and_takes_no_side",), item="3D search"),
    Mutation(
        id="observe3-taking-away-what-carries",
        path="experiments/field/observe3.py",
        find='            dl, dw = -m["force"] / max(lift, 1e-30), -m["power"] / max(S["reading"]["flow"], 1e-30)',
        replace='            dl, dw = m["force"] / max(lift, 1e-30), m["power"] / max(S["reading"]["flow"], 1e-30)',
        defect="openings are asked for where the material carries the machine, and none where it works against it",
        suites=("test_observe3::test_an_opening_goes_where_the_record_says_material_works_against_the_machine",), item="3D search"),
    Mutation(
        id="observe3-the-outline-goes-the-wrong-way",
        path="experiments/field/observe3.py",
        find='        per = np.where(o["there"], -o["gain"], o["gain"]).reshape(-1)',
        replace='        per = np.where(o["there"], o["gain"], -o["gain"]).reshape(-1)',
        defect="the outline is asked to come in where the material at the edge carries the machine, and to go out where it works against it",
        suites=("test_observe3::test_an_opening_goes_where_the_record_says_material_works_against_the_machine",), item="3D search"),
    Mutation(
        id="flow3-the-cards-backend-lacks-what-the-recorder-reads",
        path="experiments/field/flow3_cuda.py",
        find='        self.over = next(',
        replace='        self.over_ = next(',
        defect="the card's backend does not tell its over-relaxation, which the recorder of observe3.py reads: a watched run stops on the card at its first design (the first paid run of the pilot did, 2026-12-23) though every check on the processor passes",
        suites=("test_observe3::test_the_cards_backend_has_what_the_programs_ask_of_the_processors",), item="3D search"),
    Mutation(
        id="field-a-design-not-computed-scores-zero",
        path="experiments/field/cross2d_search.py",
        find="    if r[\"failed\"]:\n        return None\n    return float(np.mean(",
        replace="    if r[\"failed\"]:\n        return 0.0\n    return float(np.mean(",
        defect="a design the solver could not compute gets a combined score of zero, so 'not computed' "
               "shares a value with 'measured zero' and the search fits and builds on it",
        suites=("test_field::test_a_design_not_computed_has_no_score_and_is_not_built_on",), item="field search"),
    Mutation(
        id="field-threshold-ignores-the-still-body",
        path="experiments/field/cross2d_search.py",
        find="scale=scale, threshold=max(null, med),",
        replace="scale=scale, threshold=med,",
        defect="a stage counts as reached above the pilot's median even when a still body reads higher",
        suites=("test_field::test_thresholds_come_from_the_still_body_and_the_pilot",), item="field search"),
    Mutation(
        id="field-starts-given-to-the-wrong-designs",
        path="experiments/field/cross2d.py",
        find="np.repeat(np.asarray(draws, float), n), episodes, twins)",
        replace="np.tile(np.asarray(draws, float), n), episodes, twins)",
        defect="with every start in one batch, the starts are dealt out in the wrong order: a design's row holds "
               "readings taken from other designs' starts, and its lower quartile is over the wrong four numbers",
        suites=("test_field::test_every_start_of_a_design_is_in_one_batch_and_read_back_as_its_own",), item="field search"),
    Mutation(
        id="field-every-body-reads-the-first-designs-twin",
        path="experiments/field/cross2d.py",
        find="np.ascontiguousarray(np.asarray(v)[..., inv])",
        replace="np.ascontiguousarray(np.asarray(v)[..., inv * 0])",
        defect="an episode computed once a design is read back from the first design for every body, so a body's "
               "swim is what its actuation added to another body's drift",
        suites=("test_field::test_a_designs_unactuated_episodes_are_computed_once_and_read_for_each_of_its_starts",), item="field search"),
    Mutation(
        id="field-batch-limit-ignored",
        path="experiments/field/cross2d.py",
        find="parts = [todo] if not BATCH_MAX else",
        replace="parts = [todo] if True else",
        defect="a batch larger than the device's memory allows is sent whole",
        suites=("test_field::test_every_start_of_a_design_is_in_one_batch_and_read_back_as_its_own",), item="field search"),
    Mutation(
        id="field-control-fitness-is-the-mean-over-starts",
        path="experiments/field/cross2d_control.py",
        find="            out[i] = np.quantile(reward[i][ok], 0.25)",
        replace="            out[i] = np.mean(reward[i][ok])",
        defect="a feedback law is ranked by its mean reward over the starts: one that does well from two starts and "
               "nothing from the other two outranks one that does moderately from all four",
        suites=("test_field::test_the_control_search_ranks_whole_episodes_and_keeps_only_what_beats_the_open_loop",), item="field search"),
    Mutation(
        id="field-control-keeps-a-law-that-does-not-beat-the-open-loop",
        path="experiments/field/cross2d_control.py",
        find="        if np.isfinite(f[top]) and (best[\"fitness\"] is None or f[top] > best[\"fitness\"]):",
        replace="        if np.isfinite(f[top]):",
        defect="each generation's top law replaces the best so far whether or not it reads higher, so a design ends "
               "with a law worse than its own open-loop pattern",
        suites=("test_field::test_the_control_search_ranks_whole_episodes_and_keeps_only_what_beats_the_open_loop",), item="field search"),
    Mutation(
        id="field-water-force-counted-in-the-lattice-frame-reference",
        path="experiments/field/fs2d.py",
        find="fx, fy = fx - CX[i] * give + bvx * carried, fy - CY[i] * give + bvy * carried",
        replace="fx, fy = fx - CX[i] * give, fy - CY[i] * give",
        defect="the reference counts the momentum a body exchanges with the water in the lattice's frame: the body is "
               "also handed the momentum of the water passing its links, rho (u.n) u a unit of wet face, and a body at "
               "a surface is pushed out of the water whichever way it moves",
        suites=("test_field::test_a_body_moving_with_the_fluid_around_it_feels_no_force_from_it",), item="field search"),
    Mutation(
        id="field-water-force-counted-in-the-lattice-frame-kernels",
        path="experiments/field/fs2d_wp.py",
        find="                hx += ubx * push * part - float(cx[k]) * give   # the momentum as the body sees it (fs2d.py, GALILEI)\n"
             "                hy += uby * push * part - float(cy[k]) * give",
        replace="                hx -= float(cx[k]) * give\n"
                "                hy -= float(cy[k]) * give",
        defect="the kernels count the momentum a body exchanges with the water in the lattice's frame: light bodies "
               "afloat are carried out of the water as du/dt ~ u^2 and lost (22 of 120, 2026-12-22)",
        suites=("test_field::test_a_body_moving_with_the_fluid_around_it_feels_no_force_from_it",), item="field search"),
    Mutation(
        id="field-air-force-counted-in-the-lattice-frame-reference",
        path="experiments/field/fs2d.py",
        find="fx, fy = fx - CX[i] * give + (at(ux, OPP[i]) * push * part)[on].sum(), fy - CY[i] * give + (at(uy, OPP[i]) * push * part)[on].sum()",
        replace="fx, fy = fx - CX[i] * give, fy - CY[i] * give",
        defect="the reference counts the air's momentum on a body in the lattice's frame while the water's is counted in "
               "the body's: the two sides of a body at a surface no longer answer to the same rule",
        suites=("test_field::test_a_body_moving_with_the_fluid_around_it_feels_no_force_from_it",), item="field search"),
    Mutation(
        id="field-air-force-counted-in-the-lattice-frame-kernels",
        path="experiments/field/fs2d_wp.py",
        find="                hx += wvx[b, j, i] * push * part - float(cx[k]) * give   # the momentum as the body sees it (fs2d.py, GALILEI)\n"
             "                hy += wvy[b, j, i] * push * part - float(cy[k]) * give",
        replace="                hx -= float(cx[k]) * give\n"
                "                hy -= float(cy[k]) * give",
        defect="the kernels count the air's momentum on a body in the lattice's frame",
        suites=("test_field::test_a_body_moving_with_the_fluid_around_it_feels_no_force_from_it",), item="field search"),
    Mutation(
        id="field-lost-body-rule-not-kept-every-step",
        path="experiments/field/cross2d.py",
        find="        wp.launch(k_fastest, dim=nodes, inputs=[self.V0, self.inv_m, self.top], device=d)\n",
        replace="",
        defect="no step's node speeds are kept: a body whose corner rings past what the fluid can follow is never "
               "found lost, and its scores are read as if it had been computed",
        suites=("test_field::test_a_node_too_fast_for_one_step_is_seen_at_the_next_reading",), item="field search"),
    Mutation(
        id="field-lost-body-rule-never-starts-afresh",
        path="experiments/field/cross2d.py",
        find="        v = self.top.numpy().copy()\n        self.top.zero_()\n",
        replace="        v = self.top.numpy().copy()\n",
        defect="the fastest step so far is reported at every later reading too",
        suites=("test_field::test_a_node_too_fast_for_one_step_is_seen_at_the_next_reading",), item="field search"),
    Mutation(
        id="field-ascent-read-against-the-start-not-the-twin",
        path="experiments/field/cross2d.py",
        find='    ascend = (U["y"][-n:].mean(0) - V["y"][-n:].mean(0)) / SINK',
        replace='    ascend = (U["y"][-n:].mean(0) - U["y"][0]) / SINK',
        defect="the ascent is how far the body came up, not how much farther than its still twin: a light body that "
               "floats up with its actuation off scores for it",
        suites=("test_field::test_coming_up_from_under_water_is_read_against_a_still_twin_from_the_same_depth",), item="field search"),
    Mutation(
        id="field-ascent-starts-at-a-depth-that-depends-on-the-shape",
        path="experiments/field/cross2d.py",
        find='        return surface - SINK - (D["low"] + D["tall"]) * H0',
        replace='        return surface - SINK - D["low"] * H0',
        defect="the ascent starts with the body's lowest row, not its top, a fixed depth under the surface: a tall "
               "body starts with its top out of the water and the stage is not the same task for every shape",
        suites=("test_field::test_coming_up_from_under_water_is_read_against_a_still_twin_from_the_same_depth",), item="field search"),
    Mutation(
        id="field-ascent-scored-for-a-body-that-was-lost",
        path="experiments/field/cross2d.py",
        find="ascend=None if u_ else float(ascend[i]),",
        replace="ascend=float(ascend[i]),",
        defect="a body that could not be computed under water has an ascent score all the same: not computed is read "
               "as a measurement",
        suites=("test_field::test_coming_up_from_under_water_is_read_against_a_still_twin_from_the_same_depth",), item="field search"),
    Mutation(
        id="field-sail-gain-over-the-best-anywhere",
        path="experiments/field/cross2d_search.py",
        find="    floor = np.array([best.get(tuple(c), 0.0) for c in cells])",
        replace="    floor = np.full(len(cells), max(best.values(), default=0.0))",
        defect="the cell arm asks the model where the best design anywhere can be beaten, as the old arm did: a cell "
               "with a poor best gets no proposals and the archive is not what is searched",
        suites=("test_field::test_the_search_arms_ask_where_the_archive_gains_and_go_on_from_disk",), item="field search"),
    Mutation(
        id="field-emitter-ranked-by-score-not-by-the-archive",
        path="experiments/field/cross2d_search.py",
        find='    return -1.0 if status == "failed" else float(emitter.rank_score(status, c, previous))',
        replace='    return -1.0 if status == "failed" else float(c)',
        defect="an emitter's strategy is steered by how high a design scored, not by what it did to the archive: it "
               "refines the design it started at instead of filling cells",
        suites=("test_field::test_the_search_arms_ask_where_the_archive_gains_and_go_on_from_disk",), item="field search"),
    Mutation(
        id="field-emitters-not-kept-between-rounds",
        path="experiments/field/cross2d_search.py",
        find="        self.emit_path.write_bytes(pickle.dumps(self.emitters))\n",
        replace="",
        defect="the emitter arm's strategies are not on disk: a search started again begins new strategies and is no "
               "longer the search that was stopped",
        suites=("test_field::test_the_search_arms_ask_where_the_archive_gains_and_go_on_from_disk",), item="field search"),
    Mutation(
        id="field-task-done-at-the-pilots-median",
        path="experiments/field/cross2d_search.py",
        find='"level" in n["stages"][st] and v >= n["stages"][st]["level"]]',
        replace='v > n["stages"][st]["threshold"]]',
        defect="a design counts as having done a stage's task when it is above the median of random designs, not when it "
               "reads the task's own definition: half of all random designs have then done each task",
        suites=("test_field::test_thresholds_come_from_the_still_body_and_the_pilot",), item="field search"),
    Mutation(
        id="field-ranked-by-the-stage-it-does-best",
        path="experiments/field/cross2d_search.py",
        find='    P = np.sort(places(rows, n), axis=1)\n',
        replace='    P = np.sort(places(rows, n), axis=1)[:, ::-1]\n',
        defect="a design is ranked by its best stage: one that swims well and falls like a stone goes before one that "
               "does a little of everything",
        suites=("test_field::test_designs_are_ranked_by_the_stage_they_do_worst",), item="field search"),
    Mutation(
        id="field-missing-reading-ranked-as-the-lowest-measured",
        path="experiments/field/cross2d_search.py",
        find='np.where(np.isfinite(V), rankdata(V, method="average", axis=0) / len(ok), 0.0)',
        replace='rankdata(V, method="average", axis=0) / len(ok)',
        defect="a stage that could not be computed for a design has the place of the lowest reading that was: not "
               "computed shares a value with measured",
        suites=("test_field::test_designs_are_ranked_by_the_stage_they_do_worst",), item="field search"),
    Mutation(
        id="field-failed-design-has-a-rank",
        path="experiments/field/cross2d_search.py",
        find='    return [None if r["failed"] else float(p @',
        replace='    return [0.0 if r["failed"] else float(p @',
        defect="a design the solver could not compute has a score, and can be a cell's best where nothing else has landed",
        suites=("test_field::test_a_design_not_computed_has_no_score_and_is_not_built_on",), item="field search"),
    Mutation(
        id="field-stage-nobody-does-left-out-of-the-ranking",
        path="experiments/field/cross2d_search.py",
        find='        if ranking == "mean" and not scale > max(null, 0.0):\n',
        replace='        if not scale > max(null, 0.0):\n',
        defect="a stage in which nine of ten random designs do nothing is dropped from the ranking by the weakest stage: "
               "the search stops looking for the one thing no design can do yet",
        suites=("test_field::test_thresholds_come_from_the_still_body_and_the_pilot",), item="field search"),
    Mutation(
        id="field-arm-not-there-read-as-empty",
        path="experiments/field/cross2d_search.py",
        find='        raise FileNotFoundError(f"no arm {arm!r} with seed {seed} in {outdir}: there are {sorted(q.name for q in Path(outdir).glob(\'*.jsonl\'))}")\n',
        replace='        return []\n',
        defect="the check of an arm's elites, asked for an arm that is not in the folder, checks the pilot's designs and "
               "says nothing",
        suites=("test_field::test_a_round_is_on_disk_and_a_second_search_goes_on_from_it",), item="field search"),
    Mutation(
        id="field-new-designs-scored-apart-from-the-old",
        path="experiments/field/cross2d_search.py",
        find='    sc, best, out = scores(before + list(rows), n), {}, []\n',
        replace='    sc, best, out = scores(before, n) + scores(list(rows), n), {}, []\n',
        defect="a round's new designs are given places among themselves and compared with the archive's places among the "
               "old: the best of eight poor designs beats a cell's best",
        suites=("test_field::test_the_search_arms_ask_where_the_archive_gains_and_go_on_from_disk",), item="field search"),
    Mutation(
        id="field-hold-keeps-the-first-strokes",
        path="experiments/field/cross2d.py",
        find='    late = read_late(Bq["y"], C["y"], kh) ',
        replace='    late = hold ',
        defect="the air stage is read from the moment of letting go: a body that is pushed up by its first strokes and "
               "then falls like its still twin has kept some of its height",
        suites=("test_field::test_the_air_is_read_over_the_second_half_so_that_the_first_strokes_do_not_count",), item="field search"),
    Mutation(
        id="field-hold-read-at-an-instant-of-the-stroke",
        path="experiments/field/cross2d.py",
        find='        w = max(1, min(120, half))\n',
        replace='        w = 1\n',
        defect="the heights are single readings and not means over a period: where in its stroke a body is when the "
               "reading ends counts as flight or as falling",
        suites=("test_field::test_the_air_is_read_over_the_second_half_so_that_the_first_strokes_do_not_count",), item="field search"),
    Mutation(
        id="field-exit-read-at-its-driest-moment",
        path="experiments/field/cross2d.py",
        find='    read_afloat.held = T["wet"][at(4.0):].mean(0) - A["wet"][at(4.0):].mean(0)\n',
        replace='    read_afloat.held = T["wet"][at(4.0):].min(0) - A["wet"][at(4.0):].min(0)\n',
        defect="one splash in fourteen periods counts as having left the water",
        suites=("test_field::test_the_exit_is_also_read_as_what_the_body_sheds_over_the_whole_reading",), item="field search"),
    Mutation(
        id="field-episode-not-run-reads-zero",
        path="experiments/field/cross2d.py",
        find='                failed=np.ones(n, bool), mass=np.ones(n), strain=np.zeros(n), fast=np.zeros(n), held=np.zeros(n), sub=0)\n',
        replace='                failed=np.zeros(n, bool), mass=np.ones(n), strain=np.zeros(n), fast=np.zeros(n), held=np.zeros(n), sub=0)\n',
        defect="the readings of an episode that was not computed are zeros in the row, as if the design had been measured "
               "there and done nothing",
        suites=("test_field::test_only_the_episodes_asked_for_are_computed_and_the_rest_read_as_missing",), item="field search"),
    Mutation(
        id="field-ceiling-search-moves-numbers-it-cannot-feel",
        path="experiments/field/run_stage_ceiling.py",
        find='        self.free = np.setdiff1d(np.arange(len(self.start)), self.frozen)\n',
        replace='        self.free = np.arange(len(self.start))\n',
        defect="a search of the air stage alone walks the water's actuation fields at random: what it finds has lost what "
               "the start could do in the water",
        suites=("test_field::test_a_stage_searched_alone_keeps_what_it_cannot_feel_and_goes_on_from_disk",), item="field search"),
    Mutation(
        id="field-ceiling-design-not-computed-ranks-first",
        path="experiments/field/run_stage_ceiling.py",
        find='np.array([-np.inf if v is None else v for v in got])',
        replace='np.array([1.0 if v is None else v for v in got])',
        defect="a design that could not be computed is told to the strategy as one of the best there is, and the search "
               "is drawn to where nothing can be computed",
        suites=("test_field::test_a_stage_searched_alone_keeps_what_it_cannot_feel_and_goes_on_from_disk",), item="field search"),
    Mutation(
        id="field-ceiling-told-without-asking",
        path="experiments/field/run_stage_ceiling.py",
        find='            if np.array_equal(self.full(self.es.ask()), np.array([r["z"] for r in pending], float)):\n',
        replace='            if True:\n',
        defect="a run started again tells its strategy a generation it did not ask for: the random stream is a generation "
               "behind, and rows that are another run's are told as its own",
        suites=("test_field::test_a_stage_searched_alone_keeps_what_it_cannot_feel_and_goes_on_from_disk",), item="field search"),
    Mutation(
        id="field-fit-counts-cells-on-the-wrong-side",
        path="experiments/field/fit_shape.py",
        find='np.maximum((S * target[None] > 0).sum((1, 2)), (S * target[None] < 0).sum((1, 2)))',
        replace='(S * target[None] != 0).sum((1, 2))',
        defect="a body whose two sides strain together where the target's strain against each other covers it wholly: it "
               "does not bend",
        suites=("test_field::test_a_vector_is_fitted_to_a_body_by_its_cells",), item="field search"),
    Mutation(
        id="field-trainer-reports-the-arm-it-is-compared-with",
        path="dytiscidae/adapters/trainers/field.py",
        find='            arm = r[search.arms[0]] ',
        replace='            arm = r[search.arms[-1]] ',
        defect="the job's progress is the random arm's, not the guided one's",
        suites=("test_field::test_the_trainer_checkpoints_every_round_and_its_checkpoint_carries_the_search",), item="field search"),
    Mutation(
        id="field-water-sleeps-through-the-splash",
        path="experiments/field/cross2d.py",
        find="            if w.asleep and not clear(X, failed):\n                w.wake()\n",
        replace="",
        defect="an air episode's water is never woken: a body that comes down falls through a surface that does not "
               "answer, and reads as if it had found no water there",
        suites=("test_field::test_the_water_is_left_alone_while_every_body_is_far_above_it",), item="field search"),
    Mutation(
        id="field-air-weight-lost-while-the-water-sleeps",
        path="experiments/field/fs2d_wp.py",
        find="            hy = grav * (sh - 1.0) * r\n",
        replace="            hy = 0.0\n",
        defect="with the water asleep the air's weight in the cells a body's edge cuts through is left out of the "
               "force on it: the cheap way and the whole one are not the same measurement",
        suites=("test_field::test_the_water_is_left_alone_while_every_body_is_far_above_it",), item="field search"),
    Mutation(
        id="field-every-episode-pays-for-the-water",
        path="experiments/field/cross2d.py",
        find="        if may_sleep and k == 0 and clear(w.X.numpy(), failed):\n            w.sleep()\n",
        replace="",
        defect="the water's kernels run in every air episode again: a third of its time",
        suites=("test_field::test_the_water_is_left_alone_while_every_body_is_far_above_it",), item="field search"),
    Mutation(
        id="field-bodies-of-two-densities-share-a-twin",
        path="experiments/field/cross2d.py",
        find='for k in ("solid", "stiff", "density")], 1), axis=0,',
        replace='for k in ("solid", "stiff")], 1), axis=0,',
        defect="the still twin of a design is that of another with the same shape and another weight: it falls, floats "
               "and rises as the other does, and what the actuation is credited with is the difference in weight",
        suites=("test_field::test_a_designs_unactuated_episodes_are_computed_once_and_read_for_each_of_its_starts",), item="field search"),
    Mutation(
        id="field-block-starts-from-the-first-start-again",
        path="experiments/field/run_blocks.py",
        find='            z = np.array(row["z"], float)\n',
        replace="",
        defect="each block starts from the design the run began with: the body that was found to fly is not the one "
               "whose water field is searched, and the last design has only the last block's numbers",
        suites=("test_field::test_a_design_is_made_in_blocks_each_leaving_what_the_others_found",), item="field search"),
    Mutation(
        id="field-blocks-go-on-without-what-they-need",
        path="experiments/field/run_blocks.py",
        find='            if b.get("need") is not None and not (first is not None and first >= b["need"]):\n',
        replace="            if False:\n",
        defect="a body that does not stay up is given a water field and a crossing field all the same: the stopping "
               "rule written before the run is not kept, and the money goes on",
        suites=("test_field::test_a_design_is_made_in_blocks_each_leaving_what_the_others_found",), item="field search"),
    Mutation(
        id="field-block-goes-on-for-ever-while-it-rises",
        path="experiments/field/run_blocks.py",
        find='        if block.get("more") and last == block["generations"] and ',
        replace='        if block.get("more") and last < 5 * block["generations"] and ',
        defect="a block that is still rising is given its extra generations again and again, not once",
        suites=("test_field::test_a_design_is_made_in_blocks_each_leaving_what_the_others_found",), item="field search"),
    Mutation(
        id="field-stored-twin-of-another-weight",
        path="experiments/field/cross2d.py",
        find='for q in ("solid", "stiff", "density"))).hexdigest()',
        replace='for q in ("solid", "stiff"))).hexdigest()',
        defect="a search's store of still twins does not tell two weights of one shape apart: a lighter design is read "
               "against the fall of a heavier one",
        suites=("test_field::test_a_designs_unactuated_episodes_are_computed_once_and_read_for_each_of_its_starts",), item="field search"),
    Mutation(
        id="field-air-force-of-a-flapping-body-does-not-balance",
        path="experiments/field/fs2d_wp.py",
        find="                hy += wvy[b, j, i] * push * part - float(cy[k]) * give\n",
        replace="                hy += -float(cy[k]) * give\n",
        defect="the air's force on a body is counted in the lattice's frame: a flapping body is denied an upward push of "
               "the size of its weight that the air does pay for, and an inverted V that climbs is seen to sink",
        suites=("test_field::test_what_a_flapping_body_gains_the_air_loses",), item="field search"),
    Mutation(
        id="field-vector-read-in-another-representation",
        path="experiments/field/run_open_air.py",
        find='        return c.decode2(np.array(got["z"], float)[None], to_the_edge=got.get("rep", 2) >= 3)\n',
        replace='        return c.decode2(np.array(got["z"], float)[None])\n',
        defect="a vector fitted in the third representation is flown as the body it means in the second: its sheet is cut "
               "short two columns before each end",
        suites=("test_field::test_in_the_third_representation_a_sheet_may_run_to_the_domains_edge",), item="field search"),
    Mutation(
        id="field-lift-counts-the-first-strokes",
        path="experiments/field/cross2d.py",
        find='    lift = read_lift(L, AIR_PERIODS / 2.0, period * slow, slow)\n',
        replace='    lift = read_lift(L, 0.0, period * slow, slow)\n',
        defect="the lift is averaged from the moment of letting go: the first strokes, in air that is still at rest, carry a body on paper that its later ones do not",
        suites=("test_field::test_a_bodys_lift_is_weighed_with_its_height_held",), item="field search"),
    Mutation(
        id="field-held-body-is-not-held",
        path="experiments/field/cross2d.py",
        find="            w.support(prop, once=-1.5 * mean)\n",
        replace="",
        defect="what would keep a body from sinking is worked out and never given to it: a body is let go weightless and "
               "stays so, or falls, and its lift is read at whatever speed it has",
        suites=("test_field::test_a_bodys_lift_is_weighed_with_its_height_held",), item="field search"),
    Mutation(
        id="field-lift-accepted-against-the-flight",
        path="experiments/field/run_open_air.py",
        find="same=not lost and not (lift[0] >= 1.0 and speed < 0.0) and not (lift[0] < 0.9 and speed >= 0.0),",
        replace="same=True,",
        defect="a body said to carry more than its weight sinks at the end of its free flight, and the search that ranks "
               "by what was said goes on",
        suites=("test_field::test_a_lift_that_the_free_flight_contradicts_is_not_accepted",), item="field search"),
    Mutation(
        id="field-finer-grid-is-the-same-grid",
        path="experiments/field/run_open_air.py",
        find="        c.resolution(res)\n        if tank is not None:\n",
        replace="        c.resolution(1)\n        if tank is not None:\n",
        defect="the lift on a grid twice as fine is the search's own grid's again: whatever the grid gets wrong passes the "
               "check that was written to find it",
        suites=("test_field::test_a_body_counts_as_flying_only_when_it_passes_every_bar",), item="field search"),
    Mutation(
        id="field-grids-in-any-order-pass",
        path="experiments/field/run_open_air.py",
        find="order=rho is not None and rho >= 0.8,",
        replace="order=rho is not None,",
        defect="a grid that puts bodies in another order than a finer one is searched on all the same: what the search finds "
               "best is best on that grid only",
        suites=("test_field::test_a_grid_that_puts_bodies_in_another_order_than_a_finer_one_is_not_searched_on",), item="field search"),
    Mutation(
        id="field-block-goes-on-with-what-a-finer-grid-denies",
        path="experiments/field/run_blocks.py",
        find='                if finer is None or finer < b["need"]:\n',
        replace="                if False:\n",
        defect="a body that flies on the search's grid and not on one twice as fine is given its water and surface fields "
               "all the same",
        suites=("test_field::test_a_design_is_made_in_blocks_each_leaving_what_the_others_found",), item="field search"),
    Mutation(
        id="field-water-grids-in-any-order-pass",
        path="experiments/field/run_grid.py",
        find="passed=bool(np.isfinite(rho) and rho >= 0.7 and best))",
        replace="passed=True)",
        defect="the stages in and on the water are searched on a grid that puts their designs in another order than a finer "
               "one does",
        suites=("test_field::test_a_stage_is_searched_only_where_a_finer_grid_ranks_its_designs_alike",), item="field search"),
    Mutation(
        id="field-air-past-sound-left-to-itself",
        path="experiments/field/fs2d_wp.py",
        find="    if limit == 1 and not (rho >= AIR_LO",
        replace="    if limit == 2 and not (rho >= AIR_LO",
        defect="air squeezed out from under a wing passes the lattice's speed of sound, its density goes to ten thousands and "
               "throws the body: no thin flyer can be computed at the surface",
        suites=("test_field::test_air_squeezed_past_what_a_lattice_carries_is_put_back_and_the_rest_left_alone",), item="field search"),
    Mutation(
        id="field-glide-drag-counted-as-lift",
        path="experiments/field/cross2d.py",
        find="lift, drag = (force[:, 1] * way[:, 0] - force[:, 0] * way[:, 1]).mean() / g,",
        replace="lift, drag = force[:, 1].mean() / g,",
        defect="a body that is only slowed by the air reads as a glider: drag has a part that points up as soon as the body falls",
        suites=("test_field::test_a_body_told_to_glide_holds_a_shape_and_is_read_by_its_lift_over_its_drag",), item="field search"),
    Mutation(
        id="field-told-to-glide-and-holds-nothing",
        path="experiments/field/cross2d.py",
        find="    e = gain[b] * e + hold[b] * pose[b, j, i]",
        replace="    e = gain[b] * e",
        defect="a body told to glide holds the shape it was made in, whatever shape the search found for its glide",
        suites=("test_field::test_a_body_told_to_glide_holds_a_shape_and_is_read_by_its_lift_over_its_drag",), item="field search"),
    Mutation(
        id="field-every-stage-searches-the-glides-shape",
        path="experiments/field/run_stage_ceiling.py",
        find='    if held is not None and "glide" not in stage.split(","):',
        replace="    if False:",
        defect="a search of the air stage moves the five numbers of the shape held in a glide, which nothing it computes feels",
        suites=("test_field::test_a_body_told_to_glide_holds_a_shape_and_is_read_by_its_lift_over_its_drag",), item="field search"),
    Mutation(
        id="field-support-counted-as-lift",
        path="experiments/field/cross2d.py",
        find="        given = given - prop\n",
        replace="",
        defect="what holds a body up is counted as its own lift: a still body carries its weight",
        suites=("test_field::test_a_bodys_lift_is_weighed_with_its_height_held",), item="field search"),
    Mutation(
        id="field-lift-read-against-the-wrong-gravity",
        path="experiments/field/cross2d.py",
        find='/ steps / gravity(slow)\n',
        replace='/ steps / gravity()\n',
        defect="at half the time step the lift is divided by the whole step's gravity: the check at half the step reads a quarter of what it should add",
        suites=("test_field::test_a_bodys_lift_is_weighed_with_its_height_held",), item="field search"),
    Mutation(
        id="field-body-passes-through-itself",
        path="experiments/field/cross2d.py",
        find='            wp.launch(k_node_float, dim=nodes, inputs=[self.Txi, self.Tyi, self.Ft], device=d)\n',
        replace='',
        defect="the push between two parts of a body that meet is worked out and never reaches them: an arm goes through the other",
        suites=("test_field::test_two_parts_of_a_body_push_each_other_away_and_not_the_body",), item="field search"),
    Mutation(
        id="field-body-pushes-itself-along",
        path="experiments/field/cross2d.py",
        find='            fy = fy - wp.int64(push * y * FIX)                  # otherwise on the other side\n',
        replace='            fy = fy + wp.int64(push * wp.abs(y) * FIX)\n',
        defect="two parts of a body that meet are both pushed up: a body lifts itself by touching itself",
        suites=("test_field::test_two_parts_of_a_body_push_each_other_away_and_not_the_body",), item="field search"),
    Mutation(
        id="field-steep-arms-strain-sideways",
        path="experiments/field/cross2d.py",
        find='dirs[0, 0], dirs[0, 1], dirs[0, 2] = math.sin(a) ** 2, math.cos(a) ** 2, -np.sign(x) * math.sin(a) * math.cos(a)\n',
        replace='dirs[0, 0] = 1.0\n',
        defect="the cells of a hanging arm strain across it and not along it: it swells and does not bend",
        suites=("test_field::test_a_steep_inverted_v_strains_along_its_arms",), item="field search"),
    Mutation(
        id="field-search-pays-for-episodes-nothing-reads",
        path="experiments/field/cross2d_search.py",
        find='draws=draws, episodes=read)), cross2d.NZ\n',
        replace='draws=draws, episodes=None)), cross2d.NZ\n',
        defect="a search computes every episode a design has, those that none of its readings is read from too",
        suites=("test_field::test_every_reading_is_had_from_the_episodes_it_is_said_to_be_read_from",), item="field search"),
    Mutation(
        id="field-weaker-start-is-as-strong",
        path="experiments/field/run_stage_ceiling.py",
        find='        return np.array(got["z"], float) if strain is None else cross2d.with_strain(got["z"], strain)\n',
        replace='        return np.array(got["z"], float)\n',
        defect="a start asked for at a weaker stroke is the fitted one: five shapes are computed three times each",
        suites=("test_field::test_a_design_is_made_in_blocks_each_leaving_what_the_others_found",), item="field search"),
    Mutation(
        id="field-flight-check-passes-what-was-not-computed",
        path="experiments/field/run_open_air.py",
        find='    ok = {q: got[q] is not None and bool(',
        replace='    ok = {q: got[q] is None or bool(',
        defect="a body lost at half the time step or in the open tank passes the bar it was never read against",
        suites=("test_field::test_a_body_counts_as_flying_only_when_it_passes_every_bar",), item="field search"),
    Mutation(
        id="field-carried-counts-the-speed-it-came-in-with",
        path="experiments/field/run_open_air.py",
        find='    return 1.0 + float(v[-1] - v[k - 1]) / (len(v) - k) / gain_a_period\n',
        replace='    return 1.0 + float(v[-1]) / (len(v) - k) / gain_a_period\n',
        defect="a body still rising on what its first strokes gave it reads as one that lifts more than its weight",
        suites=("test_field::test_a_body_counts_as_flying_only_when_it_passes_every_bar",), item="field search"),
    Mutation(
        id="field-search-computed-at-another-gravity-than-its-pilot",
        path="experiments/field/cross2d_search.py",
        find='    cross2d.regime(float(n.get("g_div", 1.0)))\n',
        replace="",
        defect="a search from a pilot computed in gravity 1/64 evaluates its own designs at the base gravity: its rows "
               "and the pilot's are not the same measurement, and they are ranked together",
        suites=("test_field::test_thresholds_come_from_the_still_body_and_the_pilot",), item="field search"),
    Mutation(
        id="field-actuation-follows-the-wetness-at-once",
        path="experiments/field/cross2d.py",
        find="        wets[b, j, i] = wets[b, j, i] + rate * (w - wets[b, j, i])",
        replace="        wets[b, j, i] = w",
        defect="a cell's actuation switches between its air and its water field the moment a splash reaches it: the "
               "commanded strain jumps by its whole amplitude in a few steps and the body is struck by its own actuation",
        suites=("test_field::test_the_wetness_an_actuation_goes_by_follows_its_surroundings_and_does_not_jump",), item="field search"),
    Mutation(
        id="field-resume-starts-from-the-pilot",
        path="dytiscidae/adapters/trainers/field.py",
        find="            search.restore({k: v for k, v in payload.items()})\n",
        replace="            pass\n",
        defect="a resumed job does not put the checkpoint's rows back, so on another disk it starts again from the pilot",
        suites=("test_field::test_the_trainer_checkpoints_every_round_and_its_checkpoint_carries_the_search",), item="field search"),

    # --- one task draw per candidate (ROADMAP M2, 2026-10-08) --------------
    Mutation(
        id="batch-shares-the-first-seed",
        path="dytiscidae/envs/batchroll.py",
        find="    seeds = _per_machine(seed, k)\n    results = [MissionResult(tier=1) for _ in range(k)]\n",
        replace="    seeds = [_per_machine(seed, k)[0]] * k\n    results = [MissionResult(tier=1) for _ in range(k)]\n",
        defect="the batched path scores every machine on the first machine's draw, "
               "the generation-wide draw M2 removed",
        suites=("test_search::test_each_candidate_faces_its_own_draw",), item="draw per candidate"),
    Mutation(
        id="scatter-from-the-first-seed",
        path="dytiscidae/envs/batchroll.py",
        find="        scatter_seeds = {i: _scatter_seed(seeds[i], dom) for i in live}\n",
        replace="        scatter_seeds = {i: _scatter_seed(seeds[live[0]], dom) for i in live}\n",
        defect="each machine is stamped with its own seed but faces the first "
               "machine's scatter and task, so the stamp does not reproduce the score",
        suites=("test_search::test_each_candidate_faces_its_own_draw",), item="draw per candidate"),
    Mutation(
        id="pool-sends-every-seed-to-every-shard",
        path="dytiscidae/envs/actors.py",
        find="                kw[\"seed\"] = [kwargs[\"seed\"][i] for i in idx]\n",
        replace="                pass\n",
        defect="a shard receives the whole generation's seed list, raises in the "
               "worker, and the pool quietly re-runs the batch in the parent",
        suites=("test_search::test_each_candidate_faces_its_own_draw",), item="draw per candidate"),
    Mutation(
        id="loop-shares-the-generation-draw",
        path="dytiscidae/evolution/loop.py",
        find="        draw = [int(seeds[i]) for i in passed]\n",
        replace="        draw = int(seeds[passed[0]])\n",
        defect="evaluate_candidates passes one seed for the generation whatever "
               "draw_per_candidate says",
        suites=("test_search::test_each_candidate_faces_its_own_draw",), item="draw per candidate"),
    Mutation(
        id="placement-keeps-the-best-draw",
        path="dytiscidae/evolution/loop.py",
        find="    return results[order[(len(results) - 1) // 2]]\n",
        replace="    return results[order[-1]]\n",
        defect="the archive receives the best of a candidate's draws, the winner's "
               "curse the median exists to remove",
        suites=("test_search::test_a_candidate_is_placed_on_its_median_draw",), item="placement draws"),
    Mutation(
        id="placement-redraws-the-same-seed",
        path="dytiscidae/evolution/loop.py",
        find="    return int(np.random.default_rng([int(seed) & 0x7FFFFFFF, int(j), 0x5D]).integers(1 << 30))\n",
        replace="    return int(seed)\n",
        defect="the extra draws repeat the first, so the median is the one draw",
        suites=("test_search::test_a_candidate_is_placed_on_its_median_draw",), item="placement draws"),
    # --- the still machine is still (PAPERS_2610 item 4, 2026-10-08) -------
    Mutation(
        id="rotor-keeps-the-travel-margin",
        path="dytiscidae/envs/triphibian.py",
        find="                self.cpg.margin[k] = 0.0\n",
        replace="                pass\n",
        defect="a stopped rotor is clipped to 2.5% of top speed, so the still "
               "machine's rotors spin",
        suites=("test_physics::test_a_still_machine_is_still_from_the_first_step",), item="still machine"),
    Mutation(
        id="scatter-poses-the-body-gait",
        path="dytiscidae/envs/triphibian.py",
        find="                self.cpg.base if pose is None else pose, 0.0)\n",
        replace="                self.cpg.base, 0.0)\n",
        defect="the still machine starts at the gait's pose and its servos snap "
               "the joints to the held offset",
        suites=("test_physics::test_a_still_machine_is_still_from_the_first_step",), item="still machine"),
    # --- the antipodal heading pair (2026-10-06) ----------------------------
    Mutation(
        id="unpaired-air-half-scores-alone",
        path="dytiscidae/envs/triphibian.py",
        find="    if \"turn\" not in partner:\n        return float(signed), 0.0, None\n",
        replace="    if \"turn\" not in partner:\n        return float(signed), float(factor), None\n",
        defect="the second half of an air pair whose first half was not measurable "
               "scores its own turn with nothing to cancel against (arch51: air 0.025 from one half)",
        suites=("test_physics::test_an_unpaired_air_half_pays_nothing",), item="air pair"),
    Mutation(
        id="grpo-buffer-drops-the-air-turn-reward",
        path="dytiscidae/learning/grpo.py",
        find="        super().__init__(shaping=0.0, air_turn_reward=air_turn_reward)",
        replace="        super().__init__(shaping=0.0)",
        defect="the GRPO rows' air return is the bare competence while the ordinary rows carry the pair mean",
        suites=("test_ppo::test_the_learners_air_return_carries_the_pair_mean",), item="air learner reward"),
    Mutation(
        id="grpo-counts-a-failed-pair-as-measurable",
        path="dytiscidae/evolution/loop.py",
        find="    if seg is None or getattr(seg, \"failure\", \"\"):\n        return False\n    m = getattr(seg, \"measurements\", None) or {}\n    return (m.get(\"pair_turn_factor\")",
        replace="    if seg is None:\n        return False\n    m = getattr(seg, \"measurements\", None) or {}\n    return (m.get(\"pair_turn_factor\")",
        defect="a draw that ran the battery flat is offered to the GRPO groups as an air body",
        suites=("test_search::test_grpo_prefers_the_bodies_aloft_when_asked",), item="grpo air"),
    Mutation(
        id="shared-log-std-is-a-constant",
        path="dytiscidae/evolution/loop.py",
        find="        hidden=cfg.shared_hidden, log_std=cfg.shared_log_std)",
        replace="        hidden=cfg.shared_hidden)",
        defect="--policy-log-std is accepted and the shared policy starts at -0.5 regardless",
        suites=("test_ppo::test_the_shared_policy_starts_at_the_configured_log_std",), item="shared policy init"),
    Mutation(
        id="air-turn-reward-pays-the-unmeasurable",
        path="dytiscidae/learning/ppo.py",
        find="        if (m.get(\"pair_turn_factor\") or 0.0) > 0.0 and m.get(\"pair_turn_mean\") is not None:",
        replace="        if m.get(\"pair_turn_mean\") is not None:",
        defect="the learner's air return pays a pair mean from a draw that was not "
               "aloft or not served through the command (could-not-measure as measured)",
        suites=("test_ppo::test_the_learners_air_return_carries_the_pair_mean",), item="air learner reward"),
    Mutation(
        id="air-turn-reward-inert",
        path="dytiscidae/learning/ppo.py",
        find="    if tag == \"air\" and air_turn_reward > 0.0:",
        replace="    if False:",
        defect="the flag is accepted and the learner's air return stays the competence alone",
        suites=("test_ppo::test_the_learners_air_return_carries_the_pair_mean",), item="air learner reward"),
    Mutation(
        id="batch-rewards-skip-the-learner-reward",
        path="dytiscidae/envs/batchroll.py",
        find="                coll.finish(buffer, [learner_reward(x, dom.value, getattr(buffer, \"air_turn_reward\", 0.0))\n                                     for x in segs], tag=dom.value, groups=live_groups)",
        replace="                coll.finish(buffer, [x.competence for x in segs], tag=dom.value, groups=live_groups)",
        defect="the batched path hands the buffer the bare competence, so the flag never reaches a run",
        suites=("test_search::test_the_learners_air_return_reaches_the_buffer",), item="air learner reward"),
    Mutation(
        id="worker-spec-drops-the-air-turn-reward",
        path="dytiscidae/envs/actors.py",
        find="                float(getattr(buffer, \"air_turn_reward\", 0.0)) if buffer is not None else 0.0,\n            )\n",
        replace="                0.0,\n            )\n",
        defect="the parent's air_turn_reward never reaches a worker's buffer, so a run "
               "with the flag replicates one without it (arch53's first launch)",
        suites=("test_search::test_the_learners_air_return_crosses_the_worker_pool",), item="air learner reward"),
    Mutation(
        id="air-height-adds-to-the-turn",
        path="dytiscidae/envs/triphibian.py",
        find="    return float(turn) * (0.5 + 0.5 * float(height))\n",
        replace="    return 0.5 * float(turn) + 0.5 * float(height)\n",
        defect="air pays a still glider for the height its airframe keeps, the leak "
               "the 2026-10-09 rule closed",
        suites=("test_physics::test_air_is_scored_on_a_mirrored_turn",
                "test_search::test_the_heading_pair_cancels_what_the_command_did_not_choose"), item="air pair"),
    Mutation(
        id="air-pair-turns-the-same-way",
        path="dytiscidae/envs/tasks.py",
        find="        Phase(ph.kind, ph.start, _wrap(-ph.heading), ph.speed, ph.depth)\n",
        replace="        Phase(ph.kind, ph.start, ph.heading, ph.speed, ph.depth)\n",
        defect="the air pair repeats the turn, so lateral drift toward the drawn "
               "side does not cancel",
        suites=("test_physics::test_air_is_scored_on_a_mirrored_turn",
                "test_search::test_the_heading_pair_cancels_what_the_command_did_not_choose"), item="air pair"),
    Mutation(
        id="pair-takes-the-better-half",
        path="dytiscidae/envs/triphibian.py",
        find="        along = 0.5 * (cruise[\"along\"] + p[\"along\"])\n",
        replace="        along = max(cruise[\"along\"], p[\"along\"])\n",
        defect="the pair pays the better of the two headings, so a design that "
               "goes one way scores whenever either draw points there",
        suites=("test_search::test_the_heading_pair_cancels_what_the_command_did_not_choose",), item="heading pair"),
    Mutation(
        id="antipode-keeps-the-heading",
        path="dytiscidae/envs/tasks.py",
        find="              _wrap(ph.heading + math.pi) if ph.kind == CRUISE else ph.heading, ph.speed,\n",
        replace="              ph.heading, ph.speed,\n",
        defect="the second half repeats the first heading, so nothing cancels",
        suites=("test_search::test_the_heading_pair_cancels_what_the_command_did_not_choose",), item="heading pair"),
    Mutation(
        id="pair-skipped-on-the-batched-path",
        path="dytiscidae/envs/batchroll.py",
        find="        if dom.value in PAIRED_MEDIA:\n",
        replace="        if False:\n",
        defect="the search scores single headings while every verification scores "
               "the pair -- the two evaluation paths disagree again",
        suites=("test_search::test_the_heading_pair_cancels_what_the_command_did_not_choose",), item="heading pair"),
    Mutation(
        id="pair-second-half-not-rewound",
        path="dytiscidae/envs/evaluate.py",
        find="    env.rng.bit_generator.state = state\n",
        replace="",
        defect="the second half starts from another reset draw, so passive motion "
               "differs between the halves and no longer cancels",
        suites=("test_search::test_the_heading_pair_cancels_what_the_command_did_not_choose",), item="heading pair"),
    Mutation(
        id="tier2-heading-fixed",
        path="dytiscidae/envs/evaluate.py",
        find="        task = schedule_for(dom, rng)\n",
        replace="        task = None\n",
        defect="Tier-2 verifies at one fixed heading, the defect it exists to catch",
        suites=("test_search::test_tier2_draws_its_headings",), item="heading pair"),
    # --- the auditor's held-out check, per medium (2026-10-06) -------------
    Mutation(
        id="audit-held-out-reads-only-the-mission",
        path="dytiscidae/evolution/auditor.py",
        find="        if base > 1e-6 or media:\n",
        replace="        if base > 1e-6:\n",
        defect="the held-out check is skipped whenever the mission is zero -- every "
               "audit of arch48 -- so a credit earned at one seed is never re-measured",
        suites=("test_search::test_an_audit_re_measures_each_credited_medium_at_unseen_seeds",),
        item="winner's curse"),
    Mutation(
        id="audit-perturbation-reads-only-the-mission",
        path="dytiscidae/evolution/auditor.py",
        find="        if media or base > 1e-6:\n",
        replace="        if base > 1e-6:\n",
        defect="the perturbation check is skipped whenever the mission is zero, so "
               "a design that needs the model exactly right is never noticed",
        suites=("test_search::test_an_audit_re_measures_each_credited_medium_at_unseen_seeds",),
        item="winner's curse"),
    Mutation(
        id="audit-retained-defaults-to-one",
        path="dytiscidae/evolution/auditor.py",
        find="    retained_fraction: float | None = None\n",
        replace="    retained_fraction: float | None = 1.0\n",
        defect="an audit that re-measured nothing reports that it kept everything",
        suites=("test_search::test_an_audit_re_measures_each_credited_medium_at_unseen_seeds",),
        item="winner's curse"),
    Mutation(
        id="audit-missing-medium-reads-zero",
        path="dytiscidae/evolution/auditor.py",
        find="                    if k in segs:           # a medium not re-run is not a zero\n"
             "                        held[k].append(float(segs[k].competence) / media[k])\n",
        replace="                    held[k].append(float(getattr(segs.get(k), 'competence', 0.0))"
                " / media[k])\n",
        defect="a medium the re-run did not measure is counted as a collapse to zero",
        suites=("test_search::test_an_audit_re_measures_each_credited_medium_at_unseen_seeds",),
        item="winner's curse"),
    # --- evidence: when a pass share certifies a bar (2026-10-06) -----------
    Mutation(
        id="no-model-verdict-reads-the-share-not-the-bound",
        path="dytiscidae/domain/evidence.py",
        find="    if still_hi < elite_lo:\n        return CERTIFIED",
        replace="    if still_k / max(still_n, 1) < elite_k / elite_n:\n        return CERTIFIED",
        defect="a bar is certified whenever still machines clear it less often "
               "than elites in the sample, however few of either were run",
        suites=("test_domain",), item="no-model gate"),
    Mutation(
        id="clopper-pearson-upper-is-two-sided",
        path="dytiscidae/domain/evidence.py",
        find="    alpha = 1.0 - confidence\n",
        replace="    alpha = (1.0 - confidence) / 2\n",
        defect="the one-sided bound is computed at the two-sided level, so every "
               "certificate is harder to earn than the stated confidence",
        suites=("test_domain",), item="no-model gate"),

    # --- promotion telemetry ------------------------------------------------
    Mutation(
        id="promote-drops-tier1-media",
        path="dytiscidae/evolution/loop.py",
        find='                                   "tier1_media": {\n',
        replace='                                   "tier1_media_dropped": {\n',
        defect="the promote event stops carrying the Tier-1 per-medium competence, "
               "so the Tier-1/Tier-2 gap can only be recovered by a join that "
               "breaks at every descriptor refit",
        suites=("test_search::test_promotion_spends_refinement_and_keeps_what_it_buys",), item="tier-gap telemetry"),

    Mutation(
        id="score-ignores-the-competence-floor",
        path="dytiscidae/evolution/loop.py",
        find="    floored = below_competence_floor(state.island, result)\n",
        replace="    floored = False\n",
        defect="a design competent in none of its island's media is ranked like "
               "any other, so a machine that does nothing stands where the "
               "window puts it",
        suites=("test_search::test_the_scalar_stands_at_zero_below_the_competence_floor",), item="blend wiring"),
    Mutation(
        id="mission-weight-back-in-the-blend",
        path="dytiscidae/evolution/loop.py",
        find="    mission_weight: float = 0.0\n",
        replace="    mission_weight: float = 0.30\n",
        defect="0.3 of the scalar is a term that is zero for 97-100% of every "
               "island's window",
        suites=("test_search::test_the_scalar_stands_at_zero_below_the_competence_floor",), item="blend wiring"),
    Mutation(
        id="place-forgets-the-floor",
        path="dytiscidae/evolution/loop.py",
        find='objectives=obj,\n                               at_floor=sc["at_floor"], floor_rank=sc["frank"])',
        replace='objectives=obj, floor_rank=sc["frank"])',
        defect="the archive is never told a design is at the floor, so it "
               "displaces a ranked incumbent on the strength of a tie",
        suites=("test_search::test_the_scalar_stands_at_zero_below_the_competence_floor",), item="blend wiring"),
    Mutation(
        id="dry-run-forgets-the-floor",
        path="dytiscidae/evolution/loop.py",
        find='sc["obj"], at_floor=sc["at_floor"],\n                                   floor_rank=sc["frank"])',
        replace='sc["obj"], floor_rank=sc["frank"])',
        defect="the refinement funnel's dry status calls a floored design a "
               "replacement the real placement then refuses",
        suites=("test_search::test_the_scalar_stands_at_zero_below_the_competence_floor",), item="blend wiring"),
    Mutation(
        id="verify-offers-verified-designs",
        path="dytiscidae/evolution/loop.py",
        find="    for elite in curator.promotion_candidates(3):",
        replace="    for elite in sorted(archive.cells.values(), key=lambda e: -e.fitness)[:3]:",
        defect="the verification round takes the top three by fitness, so two "
               "verified elites at the top leave it one design to try",
        suites=("test_search::test_verification_offers_designs_not_yet_verified",), item="blend wiring"),
    Mutation(
        id="seeds-scored-without-the-shared-policy",
        path="dytiscidae/evolution/loop.py",
        find="            seeds, cfg, identify=True, spec=spec, seeds=seed_seeds,\n"
             "            shared=state.shared, pool=state.pool)",
        replace="            seeds, cfg, identify=True, spec=spec, seeds=seed_seeds,\n"
                "            pool=state.pool)",
        defect="the seeds are scored without the shared policy but stamped "
               "scored_with_shared_policy, so the film drives a seed elite with "
               "a controller that never produced its record (2026-10-10)",
        suites=("test_search::test_seeds_are_scored_with_the_shared_policy",), item="blend wiring"),
    Mutation(
        id="reeval-reuses-the-stored-seed",
        path="dytiscidae/evolution/loop.py",
        find='["reeval"], elite, int(rng.integers(1 << 30))))',
        replace='["reeval"], elite, int(elite.meta.get("eval_seed") or 0)))',
        defect="a re-evaluation runs at the seed that scored the elite, so it "
               "measures the same draw again and the median of its draws is one draw",
        suites=("test_search::test_an_archived_elite_is_re_run_at_a_fresh_seed_and_kept_at_its_median_cpu",
                "test_search::test_an_elite_is_re_measured_at_fresh_draws_and_kept_at_its_median"), item="re-evaluation"),
    Mutation(
        id="reeval-commits-to-the-window",
        path="dytiscidae/evolution/loop.py",
        find="commit=False, at_cell=elite.cell)",
        replace="commit=True, at_cell=elite.cell)",
        defect="a re-evaluation feeds the curriculum window, the judge and the "
               "descriptor buffer, so one design is counted once per re-run",
        suites=("test_search::test_an_archived_elite_is_re_run_at_a_fresh_seed_and_kept_at_its_median_cpu",
                "test_search::test_an_elite_is_re_measured_at_fresh_draws_and_kept_at_its_median"), item="re-evaluation"),
    Mutation(
        id="reeval-records-nothing",
        path="dytiscidae/evolution/loop.py",
        find="    out = state.archive.record_draw(elite, draw)\n",
        replace='    out = {"n": 1, "median_base": 0.0, "removed": []}\n',
        defect="a re-evaluation is run and logged but never reaches the elite's "
               "buffer, so its score stays the single draw it began with",
        suites=("test_search::test_an_archived_elite_is_re_run_at_a_fresh_seed_and_kept_at_its_median_cpu",
                "test_search::test_an_elite_is_re_measured_at_fresh_draws_and_kept_at_its_median"), item="re-evaluation"),
    Mutation(
        id="reeval-re-identifies",
        path="dytiscidae/evolution/loop.py",
        find='            stored = bool(MobilityBasis.bases_from_record(elite.meta.get("mobility_basis")))\n',
        replace='            stored = False\n',
        defect="a re-evaluation re-identifies the axes, so a draw varies the basis as well as the task",
        suites=("test_search::test_a_reevaluation_runs_at_the_stored_basis_cpu",), item="re-evaluation"),
    Mutation(
        id="reeval-drops-the-stored-basis",
        path="dytiscidae/evolution/loop.py",
        find='                       if b[3] == ["reeval"] else None for b in built],',
        replace='                       if False else None for b in built],',
        defect="a re-evaluation is told not to identify but is given no basis, so it runs on none",
        suites=("test_search::test_a_reevaluation_runs_at_the_stored_basis_cpu",), item="re-evaluation"),
    Mutation(
        id="reeval-blanks-the-identification-record",
        path="dytiscidae/evolution/loop.py",
        find='    if not result.mobility:\n        for key in ("mobility_rank"',
        replace='    if False:\n        for key in ("mobility_rank"',
        defect="a draw at the stored basis overwrites the elite's identification record with an empty one",
        suites=("test_search::test_a_reevaluation_runs_at_the_stored_basis_cpu",), item="re-evaluation"),

    # --- the learner's arithmetic -----------------------------------------
    Mutation(
        id="gae-drops-the-recursion",
        path="dytiscidae/learning/ppo.py",
        find="                last = delta + self.gamma * self.lam * last",
        replace="                last = delta",
        defect="GAE degenerates to the one-step TD error at every lambda",
        suites=("test_ppo",), item="C/D advantage"),
    Mutation(
        id="gae-bootstraps-past-the-end",
        path="dytiscidae/learning/ppo.py",
        find="                nxt = val[i + 1] if i + 1 < n else 0.0",
        replace="                nxt = val[i + 1] if i + 1 < n else val[i]",
        defect="the terminal bootstrap is the last value instead of zero",
        suites=("test_ppo",), item="D target/bootstrap"),
    Mutation(
        id="return-loses-the-baseline",
        path="dytiscidae/learning/ppo.py",
        find="            RET.append(adv + val)",
        replace="            RET.append(adv)",
        defect="the value target is the advantage, not advantage plus value",
        suites=("test_ppo",), item="D return"),
    Mutation(
        id="gamma-ignored-in-shaping",
        path="dytiscidae/learning/ppo.py",
        find="                rew = rew + self.shaping * (self.gamma * nxt - phi)",
        replace="                rew = rew + self.shaping * (nxt - phi)",
        defect="potential shaping stops telescoping, so it changes the optimum",
        suites=("test_ppo",), item="D reward shaping"),
    Mutation(
        id="terminal-scale-disabled",
        path="dytiscidae/learning/ppo.py",
        find="        return {k: max(float(np.std(v)), 0.05) for k, v in by.items()}",
        replace="        return {k: 1.0 for k, v in by.items()}",
        defect="per-segment-kind reward scaling is off; water sets the gradient",
        suites=("test_ppo",), item="D reward"),

    # --- the update -------------------------------------------------------
    Mutation(
        id="clip-does-not-clip",
        path="dytiscidae/learning/ppo.py",
        find="                ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()",
        replace="                ratio * a, ratio * a).mean()",
        defect="PPO's clipped surrogate becomes the unclipped one",
        suites=("test_ppo",), item="J/PPO clip"),
    Mutation(
        id="policy-loss-sign-flipped",
        path="dytiscidae/learning/ppo.py",
        find="            pi_loss = -torch.min(",
        replace="            pi_loss = torch.min(",
        defect="the policy ascends away from the reward",
        suites=("test_ppo",), item="C gradient"),
    Mutation(
        id="optimiser-never-steps",
        path="dytiscidae/learning/ppo.py",
        find="            opt.step()",
        replace="            pass  # opt.step()",
        defect="the update computes a gradient and never applies it",
        suites=("test_ppo",), item="C parameter update"),
    Mutation(
        id="anneal-never-reaches-the-optimiser",
        path="dytiscidae/learning/ppo.py",
        find="        group[\"lr\"] = lr_now",
        replace="        group[\"lr\"] = float(lr)",
        defect="the annealed rate is reported but the optimiser keeps the base rate",
        suites=("test_ppo",), item="C scheduler"),
    Mutation(
        id="entropy-reverted-to-cross-entropy",
        path="dytiscidae/learning/ppo.py",
        find="        return self.entropy_of(self.latent(obs))",
        replace="        return -self._log_prob_under(\n"
                "            self.latent(obs), torch.tanh(self.latent(obs).sample())).mean()",
        defect="the entropy bonus goes back to having no expected gradient",
        suites=("test_ppo",), item="J regression / D entropy"),
    Mutation(
        id="kl-reverted-to-the-naive-estimator",
        path="dytiscidae/learning/ppo.py",
        find="                kl = float((logr.exp() - 1.0 - logr).mean().item())",
        replace="                kl = float((-logr).mean().item())",
        defect="the KL that target_kl stops on can go negative again",
        suites=("test_ppo",), item="J regression"),
    Mutation(
        id="non-finite-guard-removed",
        path="dytiscidae/learning/ppo.py",
        find="    if nonfinite:\n        return {\"transitions\": n,",
        replace="    if False:\n        return {\"transitions\": n,",
        defect="a NaN reward is consumed and poisons every weight again",
        suites=("test_ppo",), item="J regression / E NaN"),

    # --- the policy -------------------------------------------------------
    Mutation(
        id="tanh-jacobian-dropped",
        path="dytiscidae/learning/ppo.py",
        find="        return (base.log_prob(u).sum(-1)\n"
             "                - torch.log1p(-a.pow(2) + 1e-6).sum(-1))",
        replace="        return base.log_prob(u).sum(-1)",
        defect="the squashed density loses its change-of-variables term",
        suites=("test_ppo",), item="C correctness"),
    Mutation(
        id="observation-normaliser-does-not-scale",
        path="dytiscidae/learning/ppo.py",
        find="            (obs - self.obs_mean) / torch.sqrt(self.obs_var + 1e-8), -10.0, 10.0)",
        replace="            (obs - self.obs_mean), -10.0, 10.0)",
        defect="observations are centred but not scaled",
        suites=("test_ppo",), item="B numerical oracle"),
    Mutation(
        id="running-variance-is-wrong",
        path="dytiscidae/learning/ppo.py",
        find="        m2 = (self.obs_var * self.obs_count + b_var * b_n\n"
             "              + delta.pow(2) * self.obs_count * b_n / total)",
        replace="        m2 = self.obs_var * self.obs_count + b_var * b_n",
        defect="the parallel variance update drops its correction term",
        suites=("test_ppo",), item="B numerical oracle"),

    # --- reproducibility --------------------------------------------------
    Mutation(
        id="torch-seed-removed-from-run-search",
        path="dytiscidae/evolution/loop.py",
        find="        _torch.manual_seed(int(cfg.seed))",
        replace="        pass  # _torch.manual_seed(int(cfg.seed))",
        defect="the shared policy's initial weights stop following --seed",
        suites=("test_ppo",), item="J regression / H seed"),
    Mutation(
        id="learner-rng-not-checkpointed",
        path="dytiscidae/evolution/loop.py",
        find="    if state.learner_rng is not None:\n"
             "        payload[\"learner_rng_state\"] = state.learner_rng.bit_generator.state",
        replace="    if False:\n"
                "        payload[\"learner_rng_state\"] = state.learner_rng.bit_generator.state",
        defect="a resume takes a different sequence of gradient steps",
        suites=("test_ppo",), item="J regression / H random state"),
    Mutation(
        id="torch-rng-not-checkpointed",
        path="dytiscidae/evolution/loop.py",
        find="            payload[\"torch_rng_state\"] = (\n                _torch.get_rng_state().numpy().copy())",
        replace="            payload[\"torch_rng_state\"] = None",
        defect="a resume explores with a different noise stream",
        suites=("test_ppo",), item="J regression / H random state"),
    Mutation(
        id="update-shuffles-from-the-global-stream",
        path="dytiscidae/learning/ppo.py",
        find="    shuffler = rng if rng is not None else np.random.default_rng()",
        replace="    shuffler = np.random.default_rng()",
        defect="the caller's stream is ignored, so the update is not reproducible",
        suites=("test_ppo",), item="H reproducibility"),

    # --- physics ----------------------------------------------------------
    Mutation(
        id="hull-buckling-exponent",
        path="dytiscidae/physics/structure.py",
        find="    return knockdown * (n**2 - 1) * e_prime * wall**3 / (",
        replace="    return knockdown * (n**2 - 1) * e_prime * wall**2 / (",
        defect="the buckling allowable loses its cubic wall-thickness dependence",
        suites=("test_hull_buckling", "test_math"), item="C formula"),
    Mutation(
        id="jet-thrust-is-linear-in-flow",
        path="dytiscidae/physics/jet.py",
        find="        thrust_mag = coeff * rho * q * np.abs(q) / area",
        replace="        thrust_mag = coeff * rho * np.abs(q) / area",
        defect="jet thrust stops being a momentum flux",
        suites=("test_jet_energy",
                "test_physics::test_jet_thrust_matches_momentum_flux"),
        item="C formula"),

    # --- the variation operators ------------------------------------------
    #
    # `mut_gait` exists only to be a *joint* move; every way it can quietly
    # become axis-aligned looks identical to every other genome test, because
    # the children still build and still differ from their parents.
    Mutation(
        id="gait-drops-phase-and-rest",
        path="dytiscidae/core/genome.py",
        find="        part.phase_offset = float(rng.uniform(0.0, 2 * math.pi))\n"
             "        part.neutral = float(rng.uniform(0.2, 0.8))",
        replace="        pass  # phase and rest left where the parent had them",
        defect="mut_gait degrades to an amplitude-and-frequency move, so two of "
               "the four coordinates the thrust sweep needed never move",
        suites=("test_search::test_the_gait_operator_moves_every_coordinate_at_once",), item="arch39 S jointness"),
    Mutation(
        id="gait-touches-one-part",
        path="dytiscidae/core/genome.py",
        find="    g.flap_frequency = float(rng.uniform(1.5, 12.0))\n"
             "    for part in movable:",
        replace="    g.flap_frequency = float(rng.uniform(1.5, 12.0))\n"
                "    for part in movable[:1]:",
        defect="mut_gait resamples one part rather than the actuated set, which "
               "is what mut_stroke already did",
        suites=("test_search::test_the_gait_operator_moves_every_coordinate_at_once",), item="arch39 S jointness"),

    Mutation(
        id="continuous-mission-ignores-auto-reset",
        path="dytiscidae/envs/mission.py",
        find="            if int(env.data.warning[_bad].number) > bad0:\n"
             "                result.survived = False\n"
             "                result.failure = \"unstable\"\n"
             "                break\n",
        replace="",
        defect="a MuJoCo auto-reset teleports the machine mid-mission and the "
               "mission carries on across the jump (measured: survived=True, "
               "1500 of 1500 steps after a reset at step 400)",
        suites=("test_search::test_a_mujoco_auto_reset_ends_the_continuous_mission",), item="QACC auto-reset"),

    Mutation(
        id="island-best-reads-the-best-domain",
        path="dytiscidae/evolution/islands.py",
        find="    return float(np.min(comps)) ** 0.5 * float(np.mean(comps))\n\n\n"
             "@dataclass(eq=False)",
        replace="    return float(np.max(comps)) ** 0.5 * float(np.mean(comps))\n\n\n"
                "@dataclass(eq=False)",
        defect="an island's best is judged on its strongest own domain, so a "
               "one-medium specialist wins a pairing island",
        suites=("test_search::test_an_islands_best_is_judged_on_its_own_domains",), item="per-island best"),

    Mutation(
        id="triphibian-island-pays-the-best-medium",
        path="dytiscidae/evolution/islands.py",
        find="    inv = sum(1.0 / (max(float(v), 0.0) + e) for v in vals)\n"
             "    return float(3.0 / inv - e)",
        replace="    return float(max(vals))",
        defect="the triphibian island pays the best medium, so a one-medium "
               "specialist (arch45's fitness-1.0 design: air 0, water 0.337, "
               "land 0.003) outranks a machine that does all three",
        suites=("test_search::test_the_triphibian_island_pays_the_weakest_medium",),
        item="triphibian island"),

    Mutation(
        id="triphibian-ladder-reads-the-best-medium",
        path="dytiscidae/evolution/curriculum.py",
        find="    if stage <= 0:\n        return c2",
        replace="    if stage <= 0:\n        return c1",
        defect="the triphibian island's stage 0 reads the best medium, so 75% of "
               "its selection (the curriculum half at stage 0) pays a specialist",
        suites=("test_search::test_the_triphibian_island_pays_the_weakest_medium",),
        item="triphibian island"),

    Mutation(
        id="triphibian-curriculum-is-the-shared-ladder",
        path="dytiscidae/evolution/islands.py",
        find='                      weakest=spec.get("objective") == "weakest")',
        replace="                      weakest=False)",
        defect="the triphibian island is built with the shared ladder, whose "
               "stages 0-3 pay the best one or two media",
        suites=("test_search::test_the_triphibian_island_pays_the_weakest_medium",),
        item="triphibian island"),

    Mutation(
        id="competence-floor-at-zero",
        path="dytiscidae/evolution/islands.py",
        find='                and float(getattr(segs[d], "competence", 0.0)) >= COMPETENCE_FLOOR[d]):',
        replace='                and float(getattr(segs[d], "competence", 0.0)) >= 0.0):',
        defect="the competence floor is zero, so every design that has a segment "
               "clears it and the floor flags nothing",
        suites=("test_search::test_a_design_competent_in_nothing_its_island_reads_is_below_the_floor",),
        item="competence floor"),

    Mutation(
        id="competence-floor-reads-every-medium",
        path="dytiscidae/evolution/islands.py",
        find="    for d in island_media(island):\n        if (d in segs",
        replace='    for d in ("air", "water", "land"):\n        if (d in segs',
        defect="the competence floor reads all three media for every island, so a "
               "water specialist is excused by competence in a medium it does not read",
        suites=("test_search::test_a_design_competent_in_nothing_its_island_reads_is_below_the_floor",),
        item="competence floor"),

    Mutation(
        id="island-archive-read-through-the-merge",
        path="dytiscidae/ops/run.py",
        find="    if island is not None:\n        if island not in names:",
        replace="    if False:\n        if island not in names:",
        defect="one island's archive is read through the cross-island merge, so "
               "an elite that lost its cell to another island is never filmed",
        suites=("test_search::test_one_islands_archive_is_read_alone_not_through_the_merge",), item="per-island best"),

    Mutation(
        id="floor-candidate-joins-the-front",
        path="dytiscidae/evolution/archive.py",
        find="        if cand.at_floor:\n            # Floor against floor: the island's tiebreak (``islands.floor_rank``,\n            # 0 unless ``floor_tiebreak`` is on) decides which zero stays.\n            if all(e.at_floor for e in front) and cand.floor_rank > max(e.floor_rank for e in front):\n                incumbent = self.cells.get(cell) or self._representative(front)\n                cand.offspring = incumbent.offspring\n                cand.offspring_placed = incumbent.offspring_placed\n                cand.improvements = incumbent.improvements + 1\n                return \"improved\", [cand]\n            return \"rejected\", None\n",
        replace="",
        defect="a design below the competence floor joins a ranked incumbent's "
               "front on margins alone, so a machine that cannot move holds a cell",
        suites=("test_search::test_margins_alone_cannot_fill_a_cell",), item="competence floor"),

    Mutation(
        id="floor-member-survives-a-ranked-entry",
        path="dytiscidae/evolution/archive.py",
        find="        kept = [e for e in ranked if not self._dominates(obj, e.objectives)]",
        replace="        kept = [e for e in front if not self._dominates(obj, e.objectives)]",
        defect="a ranked design entering a cell leaves the floor members beside "
               "it, so large margins keep a competence-zero machine in the front",
        suites=("test_search::test_margins_alone_cannot_fill_a_cell",), item="competence floor"),

    Mutation(
        id="floor-tiebreak-ignores-rank",
        path="dytiscidae/evolution/archive.py",
        find="            if all(e.at_floor for e in front) and cand.floor_rank > max(e.floor_rank for e in front):",
        replace="            if all(e.at_floor for e in front):",
        defect="any floor challenger displaces a floor incumbent, so the cell "
               "churns on arrival order and the glider it was meant to keep is lost again",
        suites=("test_search::test_below_the_floor_an_air_island_keeps_the_design_that_stayed_aloft",),
        item="floor tiebreak"),

    Mutation(
        id="floor-rank-pays-a-failed-draw",
        path="dytiscidae/evolution/islands.py",
        find="    if getattr(seg, \"failure\", \"\"):\n        return 0.0\n",
        replace="",
        defect="a draw that ran the battery flat ranks by the time it was aloft, so rotor-hover "
               "lineages that cannot be measured to the command win the floor cells (arch54)",
        suites=("test_search::test_below_the_floor_an_air_island_keeps_the_design_that_stayed_aloft",), item="floor tiebreak"),
    Mutation(
        id="floor-rank-reads-every-island",
        path="dytiscidae/evolution/islands.py",
        find="    if \"air\" not in island_media(island):\n        return 0.0\n    seg = (getattr(result, \"segments\", {}) or {}).get(\"air\")",
        replace="    seg = (getattr(result, \"segments\", {}) or {}).get(\"air\")",
        defect="the water and land islands rank their floor members by time aloft",
        suites=("test_search::test_below_the_floor_an_air_island_keeps_the_design_that_stayed_aloft",),
        item="floor tiebreak"),

    Mutation(
        id="place-forgets-the-floor-rank",
        path="dytiscidae/evolution/loop.py",
        find="    frank = floor_rank(state.island, result) if getattr(state.config, \"floor_tiebreak\", False) else 0.0",
        replace="    frank = 0.0",
        defect="the flag is accepted and does nothing: every floor member ranks 0",
        suites=("test_search::test_the_floor_tiebreak_reaches_the_archive",),
        item="floor tiebreak"),

    Mutation(
        id="representative-is-the-max-draw",
        path="dytiscidae/evolution/archive.py",
        find="        med = draws[order[(len(draws) - 1) // 2]]",
        replace="        med = draws[order[-1]]",
        defect="an elite's score is its best draw, so re-evaluation can only "
               "raise it and the winner's curse the buffer exists to remove stays",
        suites=("test_search::test_a_cells_score_is_the_median_of_its_draws",), item="draw buffer"),

    Mutation(
        id="draw-buffer-is-unbounded",
        path="dytiscidae/evolution/archive.py",
        find="        if len(draws) > d:\n            del draws[: len(draws) - d]\n",
        replace="",
        defect="an elite keeps every draw it was ever given, so its checkpoint "
               "grows with each re-evaluation and a stale draw never ages out",
        suites=("test_search::test_a_cells_score_is_the_median_of_its_draws",), item="draw buffer"),

    Mutation(
        id="rescore-leaves-the-front-alone",
        path="dytiscidae/evolution/archive.py",
        find="        removed = self._settle(elite.cell)",
        replace="        removed = []",
        defect="a re-evaluated score that is now dominated stays in its cell's "
               "front, so the front is a record of first draws",
        suites=("test_search::test_a_cells_score_is_the_median_of_its_draws",), item="draw buffer"),

    Mutation(
        id="curriculum-reads-every-medium",
        path="dytiscidae/evolution/curriculum.py",
        find="    if domains is not None:\n        segs = {d: s for d, s in segs.items() if d in domains}",
        replace="    if False:\n        segs = {d: s for d, s in segs.items() if d in domains}",
        defect="a specialist island's curriculum pays for another medium again, "
               "so the air and land islands fill with water machines",
        suites=("test_search::test_a_specialist_islands_curriculum_reads_only_its_own_medium",), item="island purity"),

    Mutation(
        id="standing-ranks-ties-at-or-below",
        path="dytiscidae/evolution/curriculum.py",
        find="    return float(np.mean(np.asarray(window, float) < x))",
        replace="    return float(np.mean(np.asarray(window, float) <= x))",
        defect="a tie takes its own mass as rank, so a design that equals the "
               "window's mode stands high on a score everyone shares",
        suites=("test_search::test_a_score_of_zero_stands_at_zero",), item="floor rank"),

    Mutation(
        id="zero-takes-the-young-window-half",
        path="dytiscidae/evolution/curriculum.py",
        find="    if x <= ZERO_SCORE:\n        return 0.0\n    if len(window) < min_n:",
        replace="    if len(window) < min_n:",
        defect="a raw score of zero stands at 0.5 while the stage window is "
               "young, so doing nothing is paid the median early in a run",
        suites=("test_search::test_a_score_of_zero_stands_at_zero",), item="floor rank"),

    Mutation(
        id="standing-ranks-against-the-floor",
        path="dytiscidae/evolution/curriculum.py",
        find="        return [e for e in w if not (len(e) > 3 and e[3])]",
        replace="        return list(w)",
        defect="the quantile is taken over the whole window, so with most of it "
               "at the floor every competent design stands at 0.95-1.0 and the "
               "scalar separates them by 0.05",
        suites=("test_search::test_standing_ranks_only_against_designs_above_the_floor",), item="floor rank"),

    Mutation(
        id="bandit-without-an-exploration-floor",
        path="dytiscidae/evolution/curator.py",
        find="                 epsilon: float = 0.2) -> None:",
        replace="                 epsilon: float = 0.0) -> None:",
        defect="the tilted argmax alone decides every slot, so a non-structural "
               "operator with a good mean can go unpicked for 80 generations",
        suites=("test_search::test_no_operator_can_go_dormant_under_the_structural_tilt",), item="operator dormancy"),

    Mutation(
        id="tier2-caps-fitness-again",
        path="dytiscidae/evolution/curator.py",
        find='        elite.meta["tier2_fitness"] = float(tier2_fitness)\n',
        replace='        elite.meta["tier2_fitness"] = float(tier2_fitness)\n'
                '        elite.fitness = min(elite.fitness, tier2_fitness)\n',
        defect="a failed Tier-2 read caps the design's fitness, so the best design "
               "becomes the worst parent and the last migrant (ROADMAP 2026-10-10 N4)",
        suites=("test_search::test_a_tier2_failure_does_not_make_the_best_design_the_worst_parent",), item="tier-2 flag"),

    Mutation(
        id="promotion-pool-keeps-verified-elites",
        path="dytiscidae/evolution/curator.py",
        find="        pool = [e for e in self.archive.cells.values() if e.tier < 2]",
        replace="        pool = list(self.archive.cells.values())",
        defect="the promotion pool offers designs already verified, so the Tier-2 "
               "budget is spent twice on the same elite",
        suites=("test_search::test_a_tier2_failure_does_not_make_the_best_design_the_worst_parent",), item="tier-2 flag"),

    Mutation(
        id="checkpoint-asks-git-at-every-write",
        path="dytiscidae/ops/checkpoint.py",
        find="    if _PROCESS_SHA is not None:\n        return _PROCESS_SHA\n",
        replace="",
        defect="each checkpoint names whatever HEAD is when it is written, not "
               "the code the process is running",
        suites=("test_search::test_a_checkpoint_names_the_commit_the_process_started_from",), item="provenance"),

    Mutation(
        id="stale-kernel-used-anyway",
        path="dytiscidae/envs/batchroll.py",
        find='        if state == "stale":\n            _USABLE = (False, why)\n            return _USABLE\n',
        replace="",
        defect="a GPU kernel older than its source is used to score anyway, so "
               "the search and every verification run different physics",
        suites=("test_search::test_a_kernel_older_than_its_source_is_not_usable",), item="kernel freshness"),
    Mutation(
        id="cpu-fallback-with-a-gpu-present",
        path="dytiscidae/envs/device.py",
        find="    if has_gpu:\n        raise GpuUnusable(",
        replace="    if False:\n        raise GpuUnusable(",
        defect="a GPU that is present but broken, stale or out of memory sends "
               "the run to the CPU path instead of refusing it",
        suites=("test_device",), item="device choice"),
    Mutation(
        id="gpu-presence-ignores-the-pci-bus",
        path="dytiscidae/envs/device.py",
        find="    if pci.is_dir():\n",
        replace="    if False:\n",
        defect="a GPU whose driver is not loaded is read as no GPU, so a broken "
               "driver takes the CPU fallback",
        suites=("test_device",), item="device choice"),
    Mutation(
        id="run-search-skips-the-device-choice",
        path="dytiscidae/evolution/loop.py",
        find="    _backend, _why = _device.choose(_br.usable)\n",
        replace="    _ok, _why = _br.usable()\n    _backend = \"gpu\" if _ok else \"cpu\"\n",
        defect="run_search falls back to the CPU on any kernel failure, GPU or not",
        suites=("test_device",), item="device choice"),

    Mutation(
        id="worker-inherits-the-pyenv-shim",
        path="dytiscidae/envs/batchroll.py",
        find='    _os.environ["PYTHONEXECUTABLE"] = _sys.executable\n',
        replace="",
        defect="the extension import leaves PYTHONEXECUTABLE at the first python "
               "on PATH, so a spawn worker runs a different interpreter (a "
               "Python 3.9 shim) and its usable() probe aborts on Py_NewRef",
        suites=("test_search::test_a_spawned_worker_runs_the_parents_interpreter",), item="worker interpreter"),

    Mutation(
        id="restored-basis-loses-the-fresh-layout",
        path="dytiscidae/control/cpg.py",
        find="modes = np.ascontiguousarray(np.asarray(b[\"modes\"], float).T).T\n",
        replace="modes = np.asarray(b[\"modes\"], float)\n",
        defect="a basis rebuilt from an elite's record holds C-order modes, so "
               "command_params rounds ~1e-16 differently from the fresh basis and "
               "land/water amplify it (R3: stored elites do not reproduce)",
        suites=("test_math::test_a_restored_basis_commands_bit_for_bit_what_the_fresh_one_did",), item="basis restore"),

    # --- the task: each phase scored on its own purpose (2026-09-21) --------
    Mutation(
        id="cruise-pays-for-speed-in-any-direction",
        path="dytiscidae/envs/triphibian.py",
        find="                    along = float(v @ h)",
        replace="                    along = float(np.linalg.norm(v))",
        defect="a cruise phase pays for speed whatever its direction, so drifting "
               "across the commanded heading is progress again",
        suites=("test_physics",), item="task tracking"),
    Mutation(
        id="turn-counts-slowing-down",
        path="dytiscidae/envs/triphibian.py",
        find="                n = np.array([-ha[1], ha[0]])\n"
             "                if float(hb @ n) < 0.0:\n"
             "                    n = -n",
        replace="                n = (hb - ha) / max(float(np.linalg.norm(hb - ha)), 1e-9)",
        defect="a turn is read along the difference of the two headings, so a "
               "body slowing down on its launch heading scores as turning",
        suites=("test_physics",), item="task response"),
    Mutation(
        id="gain-is-ignored",
        path="dytiscidae/control/cpg.py",
        find="        if gain != 1.0:\n            out.amplitude = out.amplitude * float(gain)",
        replace="        if False:\n            out.amplitude = out.amplitude * float(gain)",
        defect="the gain channel is read and never applied, so stopping is still "
               "outside the action space",
        suites=("test_physics::test_the_gait_gain_can_stop_a_machine",),
        item="gait gain"),
    Mutation(
        id="pitch-hinge-not-emitted",
        path="dytiscidae/core/mjcf.py",
        find="        if spring is not None:\n            # Chordwise flexibility",
        replace="        if False:\n            # Chordwise flexibility",
        defect="a flexible surface compiles rigid: the gene is stored, mutated and "
               "never reaches the model",
        suites=("test_physics::test_a_flexible_wing_gives_way_under_load",),
        item="wing compliance"),
    Mutation(
        id="pitch-hinge-unmirrored",
        path="dytiscidae/core/mjcf.py",
        find="                pax = pax * np.array([-1.0, -1.0, 1.0])",
        replace="                pax = pax",
        defect="the mirrored wing's pitch hinge turns the same way in the world, so "
               "one wing of a pair washes in while the other washes out",
        suites=("test_physics::test_a_flexible_wing_gives_way_under_load",),
        item="wing compliance"),
    Mutation(
        id="pitch-damping-on-the-spring-only",
        path="dytiscidae/core/mjcf.py",
        find="math.sqrt((k + k_aero) * (inertia + armature))",
        replace="math.sqrt(k * (inertia + armature)) * 0.1",
        defect="the hinge's damping ignores the aerodynamic stiffness, the sizing "
               "that limit-cycled the gannet's wing at trim (2026-10-12)",
        suites=("test_physics::test_a_flexible_wing_gives_way_under_load",),
        item="wing compliance"),
    Mutation(
        id="wing-compliance-always-an-arm",
        path="dytiscidae/evolution/curator.py",
        find="            list(MUTATION_OPERATORS) + [n for n in extra_operators if n in OPTIONAL_OPERATORS]\n"
             "            if extra_operators else None)",
        replace="            list(MUTATION_OPERATORS) + list(OPTIONAL_OPERATORS)\n"
                "            if True else None)",
        defect="every run's bandit draws the optional operator, so a run without "
               "--wing-compliance changes its operator set and every seeded draw",
        suites=("test_physics::test_wing_compliance_is_off_unless_asked",),
        item="wing compliance"),
    Mutation(
        id="search-cli-refine-default-two",
        path="dytiscidae/ops/run.py",
        find='p.add_argument("--refine-steps", type=int, default=0,',
        replace='p.add_argument("--refine-steps", type=int, default=2,',
        defect="a search launched with no flags spends two (1+1)-ES steps per "
               "candidate selected on the draw they report, the bias ROADMAP M1 "
               "measured (8-23% of the accepted gain survives a fresh draw)",
        suites=("test_physics::test_the_search_cli_defaults_are_the_stored_run_configuration",),
        item="cli defaults"),
    Mutation(
        id="searchconfig-batch-default-four",
        path="dytiscidae/evolution/loop.py",
        find="    batch: int = 16  # candidates per generation",
        replace="    batch: int = 4  # candidates per generation",
        defect="a job-path plan that omits batch runs 4 candidates a generation, "
               "not the 16 every stored run used (ROADMAP B1)",
        suites=("test_physics::test_the_search_cli_defaults_are_the_stored_run_configuration",),
        item="cli defaults"),
    Mutation(
        id="searchconfig-one-worker",
        path="dytiscidae/evolution/loop.py",
        find="    workers: int = field(default_factory=_default_workers)",
        replace="    workers: int = 1",
        defect="a job-path plan that omits workers runs single-process (ROADMAP B1)",
        suites=("test_physics::test_the_search_cli_defaults_are_the_stored_run_configuration",),
        item="cli defaults"),
    Mutation(
        id="searchconfig-shared-policy-off",
        path="dytiscidae/evolution/loop.py",
        find="    use_shared_policy: bool = field(default_factory=_torch_importable)",
        replace="    use_shared_policy: bool = False",
        defect="a job-path plan that omits the shared policy runs without the "
               "controller every stored run trained (ROADMAP B1)",
        suites=("test_physics::test_the_search_cli_defaults_are_the_stored_run_configuration",),
        item="cli defaults"),
    Mutation(
        id="host-fluid-skips-rotors",
        path="dytiscidae/envs/batchroll.py",
        find="            if e.rotors.n:\n                e.rotors.apply(e.model, e.data, e.medium, t)\n",
        replace="",
        defect="on the CPU batched path a rotor machine flies with its rotors off",
        suites=("test_physics::test_the_host_fluid_steps_a_machine_as_the_single_path_does",),
        item="host fluid"),
    Mutation(
        id="host-fluid-skips-jets",
        path="dytiscidae/envs/batchroll.py",
        find="            if e.jets.n:\n                e.jets.apply(e.model, e.data, e.medium, t, e.timestep)\n",
        replace="",
        defect="on the CPU batched path a jet machine swims with no jet thrust",
        suites=("test_physics::test_the_host_fluid_steps_a_machine_as_the_single_path_does",),
        item="host fluid"),
    Mutation(
        id="host-fluid-no-fluid",
        path="dytiscidae/envs/batchroll.py",
        find="            e.solver.apply(e.data, t)\n",
        replace="",
        defect="on the CPU batched path no machine feels the air or the water",
        suites=("test_physics::test_the_host_fluid_steps_a_machine_as_the_single_path_does",),
        item="host fluid"),
    Mutation(
        id="cpu-path-scores-alone",
        path="dytiscidae/evolution/loop.py",
        find="        _warn_cpu_fallback()\n\n",
        replace="        _warn_cpu_fallback()\n        return [(None, None, None)] * len(genomes)\n\n",
        defect="without the kernel the batched path is skipped, as the serial "
               "fallback skipped it until 2026-10-12",
        suites=("test_physics::test_without_the_kernel_candidates_take_the_batched_path",),
        item="host fluid"),
    Mutation(
        id="cli-mission-weight-default-back",
        path="dytiscidae/ops/run.py",
        find='p.add_argument("--mission-weight", type=float, default=0.0,',
        replace='p.add_argument("--mission-weight", type=float, default=0.30,',
        defect="a search launched with no flags weights the mission term at 0.30 "
               "again, the quantile blend ARCH51 removed because mission_fraction "
               "is zero for 97-100% of every window (ROADMAP N2)",
        suites=("test_physics::test_the_search_cli_defaults_are_the_stored_run_configuration",),
        item="cli defaults"),
    Mutation(
        id="cli-drops-reeval",
        path="dytiscidae/ops/run.py",
        find="        reeval_per_generation=args.reeval_per_generation,\n",
        replace="",
        defect="--reeval-per-generation parses and is then dropped before the "
               "SearchConfig, so a run launched with re-evaluation on runs "
               "without it and its pre-registered read measures nothing",
        suites=("test_physics::test_the_search_cli_defaults_are_the_stored_run_configuration",),
        item="cli defaults"),
    Mutation(
        id="config-file-loses-to-cli-defaults",
        path="dytiscidae/ops/run.py",
        find="        if name in raw and not keep and mine == getattr(default, name):\n",
        replace="        if False:\n",
        defect="search --config keeps the command line's defaults, so a relaunch "
               "from an export silently runs a different configuration",
        suites=("test_physics::test_a_config_export_relaunches_the_same_search",), item="config export"),
    Mutation(
        id="config-file-picks-the-run-dir",
        path="dytiscidae/ops/run.py",
        find="        keep = (name in _LAUNCH_FIELDS\n",
        replace="        keep = (False\n",
        defect="search --config without --run writes into the recorded run's "
               "directory, and may inherit its resume flag",
        suites=("test_physics::test_a_config_export_relaunches_the_same_search",), item="config export"),
    Mutation(
        id="postrun-failure-is-quiet",
        path="dytiscidae/ops/run.py",
        find="    ok = rc == 0 and report\n",
        replace="    ok = True\n",
        defect="a post-run that leaves no report is recorded as fine, so a run "
               "ends without films or charts and nothing says so (arch47, arch48)",
        suites=("test_physics::test_a_failed_postrun_is_loud",), item="post-run"),
    Mutation(
        id="child-inherits-c-environment",
        path="dytiscidae/ops/run.py",
        find='        env.pop(k, None)\n    return env\n',
        replace='        env.pop(k, None)\n    return None\n',
        defect="a child Python inherits the kernel's C-level PYTHONEXECUTABLE and "
               "starts as the system interpreter, so post-run dies on import numpy",
        suites=("test_physics::test_a_child_python_is_the_venv_after_the_kernel_poisons_the_environment",),
        item="post-run environment"),
    Mutation(
        id="job-path-refuses-reeval",
        path="dytiscidae/adapters/trainers/search.py",
        find='"placement_draws", "reeval_per_generation", "reeval_depth",',
        replace='"placement_draws",',
        defect="the job path does not list the re-evaluation settings, so a plan "
               "that sets them is refused as an unknown hyperparameter and the "
               "arch51 re-evaluation loop cannot be launched as a job",
        suites=("test_search_adapter::test_the_plan_translates_into_a_search_config",),
        item="re-evaluation"),
    Mutation(
        id="single-path-drops-the-gain",
        path="dytiscidae/control/cpg.py",
        find="        return a[:n_modes], gait_gain(a[n_modes])",
        replace="        return a[:n_modes], 1.0",
        defect="the single-machine paths -- Tier-2, the mission, every film -- drive "
               "at gain one while the batched pool honours it",
        suites=("test_search::test_the_gait_gain_drives_the_same_on_every_path",),
        item="gait gain"),
    Mutation(
        id="batched-drops-the-shared-gain",
        path="dytiscidae/envs/batchroll.py",
        find="                            gain = (gain or 0.0) + float(a_np[TWIST_DIM])",
        replace="                            pass",
        defect="the pool that scores the archive ignores the shared policy's gain "
               "action while the single path applies it",
        suites=("test_search::test_the_gait_gain_drives_the_same_on_every_path",),
        item="gait gain"),
    Mutation(
        id="summed-policy-drops-the-own-gain",
        path="dytiscidae/envs/evaluate.py",
        find="                gain, has_gain = gain + float(a[self.n_modes]), True",
        replace="                pass",
        defect="the single path drops the per-candidate policy's gain intent",
        suites=("test_search::test_the_gait_gain_drives_the_same_on_every_path",),
        item="gait gain"),
    Mutation(
        id="batched-never-records-the-gain",
        path="dytiscidae/envs/batchroll.py",
        find="    if r[\"gain\"] is not None:\n        r[\"gains\"].append(r[\"gain\"])",
        replace="    pass",
        defect="the path that scores the archive publishes no gain, so a run cannot "
               "see whether its controllers throttle when told to stop",
        suites=("test_search::test_the_gait_gain_drives_the_same_on_every_path",),
        item="gait gain"),
    Mutation(
        id="audit-perturbs-another-seed",
        path="dytiscidae/evolution/auditor.py",
        find="                    alt = reevaluate(seed=seed, perturb={key: factor})",
        replace="                    alt = reevaluate(seed=0, perturb={key: factor})",
        defect="the perturbed re-run uses seed 0 -- another scatter and another task "
               "-- so the audit's ratio measures the draw, not the perturbation",
        suites=("test_search::test_an_audit_perturbs_the_scored_experiment_and_nothing_else",),
        item="audit"),
    Mutation(
        id="audit-silent-when-unmeasurable",
        path="dytiscidae/evolution/auditor.py",
        find="            rep.findings.append(Finding(\n"
             "                check=\"perturbation\", severity=\"note\",\n"
             "                detail=(\"not measurable:",
        replace="            [].append(Finding(\n"
                "                check=\"perturbation\", severity=\"note\",\n"
                "                detail=(\"not measurable:",
        defect="a design credited in no medium with mission 0 gets no perturbation "
               "finding, so a check that could not run looks like one that passed",
        suites=("test_search::test_an_audit_perturbs_the_scored_experiment_and_nothing_else",),
        item="audit"),
    Mutation(
        id="audit-base-is-the-record",
        path="dytiscidae/evolution/loop.py",
        find="            mission_fraction = float(base_result.mission_fraction)",
        replace="            mission_fraction = float(elite.meta.get(\"mission_fraction\", 0.0))",
        defect="the audit divides a re-run by the recorded score, which another path "
               "and another network earned, so the ratio is not the perturbation's",
        suites=("test_search::test_an_audit_perturbs_the_scored_experiment_and_nothing_else",),
        item="audit"),
    Mutation(
        id="air-height-counts-floating",
        path="dytiscidae/envs/triphibian.py",
        find="                        ab = (np.ones(top - lo, bool) if airborne is None\n"
             "                              else np.asarray(airborne, bool)[lo:top])",
        replace="                        ab = np.ones(top - lo, bool)",
        defect="holding height no longer asks whether the machine is in the air, "
               "so a body that fell into the sea floats to full marks",
        suites=("test_physics::test_the_seeds_include_something_that_flies", "test_physics"), item="task response"),
    Mutation(
        id="hold-ignores-sinking",
        path="dytiscidae/envs/triphibian.py",
        find="                               score=at * still * level * served)",
        replace="                               score=at * still * served)",
        defect="a hold stops asking whether the machine is still sinking, so a hull "
               "passing through the commanded depth at 0.1 m/s scores for holding it",
        suites=("test_physics",), item="task response"),
    Mutation(
        id="turn-counts-stopping",
        path="dytiscidae/envs/triphibian.py",
        find="                gain = min(float(b[\"v\"] @ n), float((b[\"v\"] - a[\"v\"]) @ n))",
        replace="                gain = float((b[\"v\"] - a[\"v\"]) @ n)",
        defect="a machine that slid away from the commanded side and stopped scores "
               "the stop as a turn toward it",
        suites=("test_physics",), item="task response"),
    Mutation(
        id="turn-ignores-airborne",
        path="dytiscidae/envs/triphibian.py",
        find="                factor = _served(a, b) * min(a.get(\"airborne\", 1.0), b.get(\"airborne\", 1.0))",
        replace="                factor = _served(a, b) * 1.0",
        defect="a turn is scored whether or not the machine is still in the air",
        suites=("test_physics",), item="task response"),
    Mutation(
        id="hold-ignores-motion",
        path="dytiscidae/envs/triphibian.py",
        find="                    still = float(np.clip(1.0 - e_m / band_m, 0.0, 1.0))",
        replace="                    still = 1.0",
        defect="a hold phase stops penalising movement, so a hull sinking through "
               "the commanded depth on the way past is holding it",
        suites=("test_physics",), item="task hold"),
    Mutation(
        id="hold-scale-is-absolute",
        path="dytiscidae/envs/triphibian.py",
        find="                    scale = max(abs(float(ph.depth) - d_start), self.DEPTH_BAND)\n"
             "                    band_m",
        replace="                    scale = 10.0\n"
                "                    band_m",
        defect="the hold's depth error is judged against a fixed band instead of "
               "the descent the command asked for, so a hull that sits where it "
               "was released earns most of it",
        suites=("test_physics",), item="task hold"),
    Mutation(
        id="land-stop-adds-to-the-walk",
        path="dytiscidae/envs/triphibian.py",
        find="            task = prog * served * (0.5 + 0.5 * second)",
        replace="            task = 0.5 * prog + 0.5 * second",
        defect="stopping on land adds to the walk instead of qualifying it, and a "
               "rock -- which stops perfectly -- scores half",
        suites=("test_physics",), item="task land"),
    Mutation(
        id="controller-is-not-told-the-task",
        path="dytiscidae/envs/triphibian.py",
        find="                self.task_channels(R, ph),",
        replace="                np.zeros(6),",
        defect="the observation stops carrying the command, so the controller is "
               "scored on a purpose it cannot see -- the defect this whole change "
               "exists to remove",
        suites=("test_physics",), item="task observed"),
    Mutation(
        id="evaluators-ask-different-tasks",
        path="dytiscidae/envs/batchroll.py",
        find="        tasks = {i: schedule_for(dom, np.random.default_rng(task_seed(scatter_seeds[i])))\n"
             "                 for i in live}\n",
        replace="        tasks = {i: schedule_for(dom) for i in live}\n",
        defect="the batched path asks every machine the default task while the "
               "single path asks the drawn one, so the search scores one experiment "
               "and every verification runs another",
        suites=("test_search::test_the_two_evaluation_paths_score_the_same_machine_the_same",), item="path agreement"),

    # --- the film is the evaluation (2026-09-21) --------------------------
    Mutation(
        id="pool-drops-the-shared-policy-from-rescores",
        path="dytiscidae/envs/actors.py",
        find="        spec = None\n        if shared is not None:\n",
        replace="        spec = None\n        if shared is not None and buffer is not None:\n",
        defect="the actor pool ships the shared policy to its workers only with a "
               "rollout buffer, so every re-score and refinement trial -- the "
               "numbers the archive keeps -- is scored without it",
        suites=("test_search::test_sharding_a_generation_does_not_change_a_score",), item="film = evaluation"),
    Mutation(
        id="level-gate-removed-from-the-task",
        path="dytiscidae/envs/triphibian.py",
        find="                            if not self.flies_level():\n"
             "                                flight = 0.0\n",
        replace="",
        defect="the air task pays holding height to any airframe that glides "
               "level for a few seconds, whatever its actuators deliver (AD)",
        suites=("test_physics::test_holding_height_is_flight_only_if_the_actuators_can",),
        item="AD level gate"),
    Mutation(
        id="level-gate-removed-from-the-ladder",
        path="dytiscidae/evolution/judge.py",
        find='        ("flies_level", "level_margin", 0.7),\n',
        replace="",
        defect="the flight rungs read trajectories only, so a glider launched at "
               "trim climbs them on its airframe (AD)",
        suites=("test_physics::test_holding_height_is_flight_only_if_the_actuators_can",),
        item="AD level gate"),
    Mutation(
        id="single-path-crossing-unscattered",
        path="dytiscidae/envs/transitions.py",
        find="    env.scatter(np.random.default_rng(transition_scatter_seed(kind)),\n"
             "                pose=getattr(controller, \"params\", None))\n",
        replace="",
        defect="Tier-2, films and probes start every crossing from the bare "
               "placement while the search scored a scattered one",
        suites=("test_search::test_the_two_evaluation_paths_score_the_same_machine_the_same",),
        item="path agreement"),
    Mutation(
        id="batched-entrainment-unreacted",
        path="dytiscidae/envs/batchroll.py",
        find="                if sol_i._prev_mbody is not None:\n"
             "                    entrainment_reaction(",
        replace="                if False:\n"
                "                    entrainment_reaction(",
        defect="the search's path lets entrained water create momentum while "
               "verification reacts it, so the two score different swimmers (AK)",
        suites=("test_search::test_the_two_evaluation_paths_score_the_same_machine_the_same",),
        item="path agreement"),
    Mutation(
        id="batched-transition-ignores-its-start",
        path="dytiscidae/envs/batchroll.py",
        find="                                   back=float((spec.transition_back or {}).get(kind, 0.0)))",
        replace="                                   back=0.0)",
        defect="the path the search scores with starts every probe at the "
               "interface while verification starts it where the curriculum "
               "says, so the two score different crossings (Y/O)",
        suites=("test_search::test_the_distance_curriculum_steps_back_only_on_evidence",),
        item="Y/O distance"),
    Mutation(
        id="distance-counts-other-distances",
        path="dytiscidae/evolution/curriculum.py",
        find="            if kind in self.kinds and abs(float(getattr(tr, \"start_back\", 0.0))\n"
             "                                          - self.back.get(kind, 0.0)) < 1e-9:",
        replace="            if kind in self.kinds:",
        defect="crossings made from an easier start count as evidence for the "
               "harder one, so the start runs away from what anyone can cross (Y/O)",
        suites=("test_search::test_the_distance_curriculum_steps_back_only_on_evidence",),
        item="Y/O distance"),
    Mutation(
        id="funnel-refines-everyone",
        path="dytiscidae/evolution/loop.py",
        find="            if w is None or w.size == 0 or (chosen is not None and not chosen[i]):",
        replace="            if w is None or w.size == 0:",
        defect="the refinement funnel is recorded and ignored: every candidate "
               "still enters every step's batch, so it saves nothing (AK)",
        suites=("test_search::test_the_refinement_funnel_refines_only_what_it_selects",),
        item="AK funnel"),
    Mutation(
        id="exploration-noise-per-shard",
        path="dytiscidae/envs/batchroll.py",
        find="        if shared is None or buffer is None:\n            return None\n",
        replace="        return None\n",
        defect="the learning rollout draws its noise from torch's stream seeded "
               "per shard, so a machine explores differently in another shard "
               "and the pool's shape changes what the learner sees (AJ)",
        suites=("test_search::test_sharding_a_generation_does_not_change_a_score",),
        item="AJ reproducibility"),
    Mutation(
        id="balance-reads-dof-not-rotors",
        path="dytiscidae/envs/actors.py",
        find="    return 18.0 + 1.7 * rotors\n",
        replace="    return 35.0 + 0.9 * float(getattr(pheno, \"n_actuated\", 0))\n",
        defect="the balanced queue predicts a machine's cost from DOF, which "
               "explains 7-19% of evaluation wall where rotors explain 25-42%, "
               "so a heavy shard can go last (AJ, 2026-10-03)",
        suites=("test_search::test_the_pool_queues_and_balances_by_rotors",),
        item="AJ cost model"),
    Mutation(
        id="queue-results-in-shard-order",
        path="dytiscidae/envs/actors.py",
        find="            for i, r in zip(idx, res):\n                results[i] = r\n",
        replace="            for i, r in zip(sorted(range(n))[len([x for x in results if x is not None]):], res):\n"
                "                results[i] = r\n",
        defect="results come back in shard order rather than to the machines "
               "that earned them once shards are not contiguous (AJ)",
        suites=("test_search::test_sharding_a_generation_does_not_change_a_score",),
        item="AJ queue"),
    Mutation(
        id="pool-map-out-of-order",
        path="dytiscidae/envs/actors.py",
        find="            return [f.result() for f in futures]\n        except Exception as exc:",
        replace="            return [f.result() for f in reversed(futures)]\n        except Exception as exc:",
        defect="a round's Tier-2 results come back to the wrong elites once they "
               "run on the workers (AL)",
        suites=("test_search::test_sharding_a_generation_does_not_change_a_score",),
        item="AL promotion"),
    Mutation(
        id="promotion-re-identifies",
        path="dytiscidae/evolution/loop.py",
        find='        bases = MobilityBasis.bases_from_record(elite.meta.get("mobility_basis"))',
        replace="        bases = {}",
        defect="a promotion re-identifies the elite at a fresh seed and hands "
               "Tier-2 a basis its Tier-1 score was not earned with (AL)",
        suites=("test_search::test_promotion_spends_refinement_and_keeps_what_it_buys",),
        item="AL promotion"),
    Mutation(
        id="promotion-es-keeps-the-worse-trial",
        path="dytiscidae/evolution/loop.py",
        find='        if refinement_improves(tr, results[i], best[i]):\n            best[i] = float(tr.mission_fraction)',
        replace='        if float(tr.mission_fraction) < best[i]:\n            best[i] = float(tr.mission_fraction)',
        defect="a promotion keeps the worst of its trials instead of the best, and never one that beats its baseline",
        suites=("test_search::test_promotion_refinement_is_one_batch",),
        item="IMPL_1010 P2"),
    Mutation(
        id="promotion-es-serial-again",
        path="dytiscidae/evolution/loop.py",
        find='    promotion_refine_parallel: bool = True',
        replace='    promotion_refine_parallel: bool = False',
        defect="the default promotion refinement is the six serial trips again",
        suites=("test_search::test_promotion_refinement_is_one_batch",),
        item="IMPL_1010 P2"),
    Mutation(
        id="promotion-es-trials-on-one-elite",
        path="dytiscidae/evolution/loop.py",
        find='            owners.append(i)',
        replace='            owners.append(0)',
        defect="every trial is credited to the first elite, so the others are never refined",
        suites=("test_search::test_promotion_refinement_is_one_batch",),
        item="IMPL_1010 P2"),
    Mutation(
        id="cli-promotion-refine-serial-default",
        path="dytiscidae/ops/run.py",
        find='        promotion_refine_parallel=not args.promotion_refine_serial,',
        replace='        promotion_refine_parallel=False',
        defect="the CLI launches the serial promotion refinement by default",
        suites=("test_physics::test_the_search_cli_defaults_are_the_stored_run_configuration",),
        item="IMPL_1010 P2"),
    Mutation(
        id="job-path-refuses-promotion-parallel",
        path="dytiscidae/adapters/trainers/search.py",
        find='    "promotion_refine_steps", "promotion_refine_parallel", "mission_weight", "reward_shaping",',
        replace='    "promotion_refine_steps", "mission_weight", "reward_shaping",',
        defect="a job's plan cannot set promotion_refine_parallel",
        suites=("test_search_adapter::test_the_plan_translates_into_a_search_config",),
        item="IMPL_1010 P2"),
    Mutation(
        id="identify-one-means-identify-all",
        path="dytiscidae/envs/batchroll.py",
        find="        wanted = [i for i in live if identify_axes[i]]",
        replace="        wanted = list(live) if any(identify_axes) else []",
        defect="one candidate due for identification identifies the whole batch, so "
               "identify_axes_every > 1 does not do what its name says (AN)",
        suites=("test_search::test_sharding_a_generation_does_not_change_a_score",),
        item="AN identify cadence"),
    Mutation(
        id="identify-list-not-sliced-per-shard",
        path="dytiscidae/envs/actors.py",
        find='                kw["identify_axes"] = [kwargs["identify_axes"][i] for i in idx]',
        replace='                kw["identify_axes"] = list(kwargs["identify_axes"])',
        defect="every shard receives the whole batch's identify list, so shard j "
               "identifies by shard 0's wishes (AN)",
        suites=("test_search::test_sharding_a_generation_does_not_change_a_score",),
        item="AN identify cadence"),
    Mutation(
        id="trim-probes-the-live-state",
        path="dytiscidae/envs/triphibian.py",
        find="        m, d = self.model, mj.MjData(self.model)",
        replace="        m, d = self.model, self.data",
        defect="measuring trim resets the simulation being run, so the first air "
               "reset of each body loses its spawn offset and later ones do not",
        suites=("test_physics",), item="film = evaluation"),
    Mutation(
        id="clearance-reads-render-geometry",
        path="dytiscidae/envs/triphibian.py",
        find="            g = np.nonzero((m.geom_bodyid != 0)\n"
             "                           & ((m.geom_contype != 0) | (m.geom_conaffinity != 0)))[0]",
        replace="            g = np.nonzero(m.geom_bodyid != 0)[0]",
        defect="clearance counts the camera's wing strips as the machine's lowest "
               "point, so a model built for filming flies a different air segment",
        suites=("test_physics",), item="film = evaluation"),
    Mutation(
        id="film-ignores-the-evaluation-seed",
        path="dytiscidae/viz/film.py",
        find='    seed = int(meta.get("eval_seed") or 0)',
        replace="    seed = 0",
        defect="the film re-runs the evaluation from a different initial condition "
               "and stamps it with the recorded score anyway",
        suites=("test_search::test_a_film_reproduces_the_scored_experiment",), item="film = evaluation"),

    Mutation(
        id="reversal-counts-agreement",
        path="dytiscidae/envs/triphibian.py",
        find="    return rate, float(np.mean(dots < 0.0))",
        replace="    return rate, float(np.mean(dots > 0.0))",
        defect="command_reversal counts steps that continue in the same direction, "
               "so a smooth controller reads as chattering and a chattering one as "
               "smooth",
        suites=("test_physics",), item="Y chatter"),
    Mutation(
        id="action-rate-penalty-ignored",
        path="dytiscidae/envs/triphibian.py",
        find="                chatter = 1.0 / (1.0 + self.action_rate_penalty * stats[0])",
        replace="                chatter = 1.0",
        defect="the command-rate penalty is configured and never applied",
        suites=("test_physics",), item="Y chatter"),

    Mutation(
        id="refit-gate-never-keeps",
        path="dytiscidae/evolution/descriptors.py",
        find="            if self.keep_if_overlap > 0.0 and self.last_overlap >= self.keep_if_overlap:",
        replace="            if False:",
        defect="the refit gate is configured and never keeps the axes, so every "
               "refit re-bins and merges the archive as before",
        suites=("test_search::test_a_refit_that_changes_nothing_can_be_skipped",), item="P refit"),

    Mutation(
        id="batched-fluid-diagnostics-stay-default",
        path="dytiscidae/envs/batchroll.py",
        find='                float(o["subf"][pa:pb].mean()) if pb > pa else 0.0)\n',
        replace="                0.0)\n",
        defect="the batched path leaves diag.mean_submerged at 0.0, so the "
               "policy the search scores is told it is dry however deep it is",
        suites=("test_search::test_the_batched_path_tells_the_policy_it_is_wet",), item="path agreement"),

    Mutation(
        id="stage-one-reads-gross-measurements",
        path="dytiscidae/evolution/curriculum.py",
        find='        for dom, key in (("air", "cruise_progress"), ("water", "cruise_progress"),',
        replace='        best = float(np.clip(1.0 - meas.get("air", {}).get("sink_rate", 9.9) / 3.0, 0.0, 1.0))\n'
                '        for dom, key in (("water", "cruise_progress"),',
        defect="the curriculum's directed stage pays for gliding from the 30 m "
               "launch again, which a machine with its actuators off also does",
        suites=("test_search::test_a_specialist_islands_curriculum_reads_only_its_own_medium",), item="sinking is not a capability"),

    # --- why nothing flew, 2026-09-23 -------------------------------------
    Mutation(
        id="strip-arm-from-frame-origin",
        path="dytiscidae/physics/fluid.py",
        find="        v_elem = v_org + _cross3(omega, pos - xipos[p.body_id])",
        replace="        v_elem = v_org + _cross3(omega, pos - xpos[p.body_id])",
        defect="the strip lever arm starts at the body frame while the velocity "
               "is at the centre of mass: flapping strips move 1.8-3.6x too fast",
        suites=("test_physics",), item="fluid kinematics"),
    Mutation(
        id="reversed-flow-mirrors-incidence",
        path="dytiscidae/physics/fluid.py",
        find="        alpha = np.where(rev, -alpha, alpha)\n",
        replace="",
        defect="flow over the trailing edge is folded by a mirror, so a plate "
               "swept backwards lifts the same way as forwards",
        suites=("test_physics",), item="fluid incidence"),
    Mutation(
        id="kramer-opposes-pitch-up",
        path="dytiscidae/physics/fluid.py",
        find="            -self.c_rot * rho * U * omega_s * p.chord**2 * p.dr,",
        replace="            self.c_rot * rho * U * omega_s * p.chord**2 * p.dr,",
        defect="rotational lift has the wrong sign and opposes nose-up pitching",
        suites=("test_physics",), item="fluid rotation"),
    Mutation(
        id="compiled-kramer-opposes-pitch-up",
        path="dytiscidae/physics/fluid_jit.py",
        find="            f_rot = -c_rot[i] * rho * U * omega_s * (chord[i] * chord[i]) * dr[i]",
        replace="            f_rot = c_rot[i] * rho * U * omega_s * (chord[i] * chord[i]) * dr[i]",
        defect="the compiled fluid step (DYTISCIDAE_FLUID_JIT) no longer computes "
               "what the numpy step does: its rotational lift has the other sign",
        suites=("test_fluid_jit::test_the_flapper_steps_the_same_on_both_paths", "test_fluid_jit"),
        item="compiled fluid step"),
    Mutation(
        id="motor-energy-from-the-torque-before-the-step",
        path="experiments/flapper/mission.py",
        find="tau = np.where(lim, f, f - self.kv * (v1 - v0))",
        replace="tau = f",
        defect="the flapper's electrical energy is read from the actuator force formed before the implicit step, not from "
               "the torque the step applied: at 1 ms T5e's hover reads 2,330 W/kg in place of 1,017",
        suites=("test_fluid_jit::test_the_motors_energy_does_not_follow_the_time_step", "test_fluid_jit"),
        item="flapper energy"),
    Mutation(
        id="compiled-step-skips-the-entrainment-reaction",
        path="dytiscidae/physics/fluid_jit.py",
        find="    if (entrain == 2 and has_prev_rho) or (entrain == 1 and has_prev_mbody):",
        replace="    if entrain == 2 and has_prev_rho:",
        defect="the compiled fluid step reacts the entrained mass only in the "
               "wetting mode: with the default it creates dm v of momentum",
        suites=("test_fluid_jit::test_seed_plans_step_the_same_on_both_paths", "test_fluid_jit"),
        item="compiled fluid step"),
    Mutation(
        id="servo-without-feed-forward",
        path="dytiscidae/envs/triphibian.py",
        find="        return tgt + self.servo_lead[: len(tgt)] * rate",
        replace="        return tgt",
        defect="the position servo lags 75 ms and a 7.3 Hz stroke reaches 27%",
        suites=("test_physics",), item="actuation"),
    Mutation(
        id="cpg-phase-on-absolute-clock",
        path="dytiscidae/control/cpg.py",
        find="            self._psi += 2.0 * np.pi * (self._f_last - f) * t",
        replace="            pass",
        defect="a frequency change jumps the stroke phase by 2 pi df t",
        suites=("test_physics",), item="control continuity"),
    Mutation(
        id="a-fall-pays-for-flight",
        path="dytiscidae/envs/triphibian.py",
        find='                res.parts = {"gate": float(credit * frac), "control": 0.0}\n'
             '                return 0.0',
        replace='                res.parts = {"gate": float(credit * frac), "control": 0.10}\n'
                '                return float(credit * frac * 0.10)',
        defect="a body that reaches the sea from the launch in under 2.8 s is "
               "paid for flight, more than one that stayed up longer",
        suites=("test_physics",), item="sinking is not a capability"),

    # --- the fluid model's open items, closed 2026-09-23..26 ---------------
    Mutation(
        id='lift-drag-explicit',
        path='dytiscidae/physics/fluid.py',
        find='        self.implicit_damping = True\n',
        replace='        self.implicit_damping = False\n',
        defect='lift and drag integrated explicitly: the corrected added mass runs the teal away in water',
        suites=('test_physics',), item='F-03'),
    Mutation(
        id='weight-cancelled-at-strips',
        path='dytiscidae/physics/fluid.py',
        find='    fb[:, 2] += m_body * GRAVITY\n',
        replace='    pass\n',
        defect="the entrained fluid's weight is not cancelled at the centre of mass",
        suites=('test_physics',), item='F-14'),
    Mutation(
        id='limiter-scales-nothing',
        path='dytiscidae/physics/fluid.py',
        find='        fb *= limit / total\n',
        replace='        pass\n',
        defect='the per-machine limiter flags but does not bound the load',
        suites=('test_physics',), item='F-04'),
    Mutation(
        id='stall-over-sixteen-degrees',
        path='dytiscidae/physics/fluid.py',
        find='SEPARATION_COMPLETE = np.radians(6.0)',
        replace='SEPARATION_COMPLETE = np.radians(16.0)',
        defect='the handover is wide again and the drop after stall shrinks',
        suites=('test_stall_blend',), item='F-08'),
    Mutation(
        id='lev-never-from-rotation',
        path='dytiscidae/physics/fluid.py',
        find='    return 1.0 - _smoothstep((ro - rlo) / (rhi - rlo))',
        replace='    return np.zeros_like(ro)',
        defect='a revolving wing gets no leading-edge vortex: the robofly reads CL 1.1',
        suites=('test_physics',), item='F-02'),
    Mutation(
        id='no-wagner-lag',
        path='dytiscidae/physics/fluid.py',
        find='        alpha_e = alpha * (1.0 - a1 - a2) + a1 * self.x[0] + a2 * self.x[1]',
        replace='        alpha_e = alpha',
        defect='an impulsively started strip carries its whole circulation at once',
        suites=('test_physics',), item='F-13'),
    Mutation(
        id='inflow-disc-halved',
        path='dytiscidae/physics/fluid.py',
        find='            k = T / (2.0 * rho * self.area)',
        replace='            k = T / (rho * self.area)',
        defect='the momentum inflow is sqrt(2) too large in hover',
        suites=('test_physics',), item='F-13'),
    Mutation(
        id='slam-four-times',
        path='dytiscidae/physics/structure.py',
        find='    k = min((math.pi / (2.0 * math.tan(dr))) ** 2, 250.0)',
        replace='    k = min((math.pi / math.tan(dr)) ** 2, 250.0)',
        defect="Wagner's slam peak is 4x too high",
        suites=('test_physics',), item='S-02'),
    Mutation(
        id='propellers-one-handed',
        path='dytiscidae/physics/rotor.py',
        find='        td = (self.handed[rows] * sgn)[:, None] * ax\n',
        replace='        td = sgn[:, None] * ax\n',
        defect='a mirrored propeller is the same hand: half the rotors push down',
        suites=('test_physics',), item='rotor'),
    Mutation(
        id='universal-built-as-hinge',
        path='dytiscidae/core/mjcf.py',
        find='            if s.part.joint == "universal":\n',
        replace='            if False:\n',
        defect='a universal joint is a plain hinge again: no wing can feather',
        suites=('test_physics',), item='AB'),
    Mutation(
        id='height-from-endpoints',
        path='dytiscidae/envs/triphibian.py',
        find='                                sink = max(sink, float(drops.max()))',
        replace='                                sink = sink',
        defect='a drop-and-recover trajectory reads as holding height',
        suites=('test_physics',), item='AE'),
    Mutation(
        id='stage-one-pays-coast',
        path='dytiscidae/evolution/curriculum.py',
        find='                v *= float(np.clip(meas.get("air", {}).get("airborne_fraction", 0.0), 0.0, 1.0))',
        replace='                v *= 1.0',
        defect="curriculum stage 1 pays the launch's coast after the machine is in the sea",
        suites=('test_physics',), item='AE'),

    # --- the rotor lookup, vectorised, 2026-10-03 ----------------------------
    Mutation(
        id='rotor-batch-one-table',
        path='dytiscidae/physics/rotor.py',
        find='    r = np.arange(len(om)) if rows is None else rows\n',
        replace='    r = (np.arange(len(om)) if rows is None else rows)[:1].repeat(len(om))\n',
        defect="every rotor of a batch is looked up in the first rotor's table",
        suites=('test_physics::test_the_rotor_batch_is_the_per_rotor_loop',), item='perf'),
    Mutation(
        id='rotor-table-one-sum',
        path='dytiscidae/physics/rotor.py',
        find='    T = np.array([np.sum(row) for row in dT * dr])\n',
        replace='    T = np.full(len(om), np.sum(dT * dr) / len(om))\n',
        defect="the vectorised table build averages thrust over the grid instead of per point",
        suites=('test_physics::test_the_rotor_batch_is_the_per_rotor_loop',), item='perf'),
    Mutation(
        id='clearance-batch-first-slice',
        path='dytiscidae/envs/triphibian.py',
        find='            e._clear_memo = (e._clearance_key(), float(np.min(diff[at:at + g.size])))\n',
        replace='            e._clear_memo = (e._clearance_key(), float(np.min(diff[:g.size])))\n',
        defect="every machine in a batch is given the first machine's clearance",
        suites=('test_physics::test_the_clearance_of_a_batch_is_each_machines_own',), item='AM'),
    Mutation(
        id='clearance-memo-keyed-on-time',
        path='dytiscidae/envs/triphibian.py',
        find='        return (d.time, d.geom_xpos.tobytes(), d.geom_xmat.tobytes(),\n                d.xpos[self.root_body].tobytes())\n',
        replace='        return (d.time,)\n',
        defect="the clearance memo answers for a restored or re-placed state at the same clock",
        suites=('test_physics::test_the_clearance_of_a_batch_is_each_machines_own',), item='AM'),
    # --- the host-side speed-up, 2026-09-27 ----------------------------------
    Mutation(
        id='batched-power-one-sum',
        path='dytiscidae/physics/energy.py',
        find='                p += float(np.sum(terms[a:b]))\n',
        replace='                p += float(np.sum(terms))\n',
        defect="every machine is charged for the whole batch's actuators",
        suites=('test_physics',), item='perf'),
    Mutation(
        id='caller-moves-state-under-launch',
        path='dytiscidae/envs/batchroll.py',
        find='                for i, e in enumerate(envs):\n                    acc[i] += e.body_twist()\n',
        replace='                for i, e in enumerate(envs):\n                    e._mj.mj_forward(e.model, e.data)\n                    acc[i] += e.body_twist()\n',
        defect='a caller refreshes the kinematics between steps, after the early launch read them',
        suites=('test_search::test_the_early_fluid_launch_changes_nothing',), item='perf'),
    # --- arch43's pool, 2026-09-26 --------------------------------------------
    Mutation(
        id='nan-observation-reaches-policy',
        path='dytiscidae/envs/batchroll.py',
        find='    return bool(np.all(np.isfinite(obs)))\n',
        replace='    return True\n',
        defect='a NaN observation reaches the shared policy and raises out of the batch',
        suites=('test_search::test_a_nan_observation_fails_the_rollout_not_the_batch',), item='arch43'),
    # --- AG and AI, 2026-09-26 ---------------------------------------------
    Mutation(
        id='level-rig-spends-battery',
        path='dytiscidae/envs/triphibian.py',
        find='            self.budget = budget\n',
        replace='            pass\n',
        defect='measuring the level margin drains the battery the segments then fly on',
        suites=('test_physics',), item='AG'),
    Mutation(
        id='rotor-torque-off-by-radius',
        path='dytiscidae/physics/rotor.py',
        find='        out += frac * np.array([n * c_t, n * R * c_q])',
        replace='        out += frac * np.array([n * c_t, n * c_q])',
        defect="the rotor table's torque loses a factor of the radius",
        suites=('test_physics',), item='AI'),
    Mutation(
        id='mut-rotor-never-adds',
        path='dytiscidae/core/genome.py',
        find='        _new_rotor(bare[int(rng.integers(len(bare)))], rng)\n        return True',
        replace='        return False',
        defect='the search can never put a propeller on a design',
        suites=('test_physics',), item='AI'),

    Mutation(
        id="rotor-thrust-at-start-of-step",
        path="dytiscidae/physics/rotor.py",
        find="            omega_e = np.where((w_ < 1e-6) | (c < 1e-12), omega, sgn * w2)\n",
        replace="            omega_e = omega\n",
        defect="rotor thrust is taken at the start-of-step spin, and a propeller entering water is fired out of it",
        suites=("test_physics",), item="rotor in water"),
    Mutation(
        id="entrainment-not-reacted",
        path="dytiscidae/physics/fluid.py",
        find="            elif self._prev_mbody is not None:\n"
             "                entrainment_reaction(",
        replace="            elif False:\n"
                "                entrainment_reaction(",
        defect="added mass grows in the mass matrix with no -dm/dt v reaction, so "
               "every step of entrainment creates dm v of momentum: the ray "
               "accelerates to 21.9 m/s after entering at 8 (AK)",
        suites=("test_physics::test_entry_shock_is_hydrodynamic_not_a_speed_limit",),
        item="AK water entry"),
    Mutation(
        id="damping-stale-at-the-surface",
        path="dytiscidae/physics/fluid.py",
        find="        return self._stale or self._count % self.REFRESH_EVERY == 0",
        replace="        return self._count % self.REFRESH_EVERY == 0",
        defect="the implicit damping is refreshed on its 4-step cadence only, so "
               "first contact with water can run three steps of water loads "
               "against a B formed in air: a strut joint thrown to 100 rad/s (AK)",
        suites=("test_physics::test_entry_shock_is_hydrodynamic_not_a_speed_limit",),
        item="AK water entry"),

    Mutation(
        id="steps-not-counted",
        path="dytiscidae/envs/triphibian.py",
        find="        self.steps_run += 1\n",
        replace="",
        defect="an evaluation reports no physics steps, and a generation's cost cannot be attributed",
        suites=("test_physics",), item="generation cost"),

    Mutation(
        id="rig-steps-charged-to-segments",
        path="dytiscidae/envs/triphibian.py",
        find="            self.rig_steps += self.steps_run - steps0\n",
        replace="",
        defect="level_margin's rig steps are counted as segment steps",
        suites=("test_physics",), item="generation cost"),

    Mutation(
        id="cost-untimed-counts-subphases",
        path="dytiscidae/evolution/loop.py",
        find='        timed = sum(v for k, v in self.seconds.items() if "." not in k)\n',
        replace="        timed = sum(self.seconds.values())\n",
        defect="a sub-phase is subtracted twice and untimed goes negative",
        suites=("test_physics",), item="generation cost"),

    Mutation(
        id="merged-rescore-halves-swapped",
        path="dytiscidae/evolution/loop.py",
        find="            results, first = both[:k], (first[0], first[1], both[k:])\n",
        replace="            results, first = both[k:], (first[0], first[1], both[:k])\n",
        defect="the merged batch hands the trials' scores to the re-score and back",
        suites=("test_search::test_merging_the_rescore_with_the_first_refinement_changes_nothing",),
        item="merged re-score"),

    # --- the harness itself (IMPL_1010 M1) ---------------------------------
    Mutation(
        id="static-check-ignores-missing-text",
        path="tools/mutate.py",
        find="        if n != 1:\n            out.append((m.id, f\"the target text appears",
        replace="        if n > 1:\n            out.append((m.id, f\"the target text appears",
        defect="the static check passes a mutation whose target text is gone",
        suites=("test_index::test_every_mutation_applies_exactly_once",),
        item="harness"),
    Mutation(
        id="static-check-ignores-missing-tests",
        path="tools/mutate.py",
        find="            if defs[module] is None or "
             "(func and func not in defs[module]):",
        replace="            if defs[module] is None:",
        defect="the static check passes a mutation that names a test function that does not exist",
        suites=("test_index::test_every_mutation_applies_exactly_once",),
        item="harness"),
    Mutation(
        id="skipped-function-reads-survived",
        path="tools/mutate.py",
        find="    if rc == 3:\n        return \"NOT RUN\"\n",
        replace="",
        defect="a named function that skipped is read as a mutant that survived",
        suites=("test_index::test_every_mutation_applies_exactly_once",),
        item="harness"),

    Mutation(
        id="mean-not-padded",
        path="dytiscidae/learning/ppo.py",
        find="                blocks = [obs[j:j + MEAN_MIN_ROWS]\n"
             "                          for j in range(0, obs.shape[0], MEAN_MIN_ROWS)]\n",
        replace="                blocks = [obs]\n",
        defect="a row's action on the mean depends on how many rows share its batch",
        suites=("test_ppo",), item="merged re-score"),

    # --- the job layer ----------------------------------------------------
    Mutation(
        id="job-accepts-any-transition",
        path="dytiscidae/domain/job.py",
        find="        if to not in _ALLOWED[self.status]:",
        replace="        if False:",
        defect="the job lifecycle stops rejecting impossible transitions",
        suites=("test_domain",), item="A/D state machine"),

    # --- the index --------------------------------------------------------
    Mutation(
        id="index-generator-drifts",
        path="tools/index_gen.py",
        find="             \"is in `CLAUDE.md`.\", \"\"]",
        replace="             \"is in `CLAUDE.md`.\", \"\", \"drifted\"]",
        defect="the committed index stops matching what the source generates",
        suites=("test_index",), item="A/J index gate"),
    # --- the critic's label and calibration (2026-10-03) ------------------
    # --- crossings (ARCH46_SPEC §8, 2026-10-03) ------------------------------
    Mutation(
        id="crossing-hold-gate-off",
        path="dytiscidae/envs/transitions.py",
        find="        r.crossed = cross >= 0 and not r.failure and r.hold >= HOLD_PASS",
        replace="        r.crossed = cross >= 0 and not r.failure",
        defect="a crossing made before the command counts: a falling body crosses air_to_water",
        suites=("test_search::test_a_crossing_is_commanded_and_a_still_machine_makes_none",),
        item="ARCH46 8"),
    Mutation(
        id="crossing-passes-through-and-counts",
        path="dytiscidae/envs/transitions.py",
        find="        elif cross >= 0 and (medium_of(env) is not self.target",
        replace="        elif False and (medium_of(env) is not self.target",
        defect="reaching the target and leaving it again counts as a crossing",
        suites=("test_search::test_a_crossing_is_commanded_and_a_still_machine_makes_none",),
        item="ARCH46 8"),
    Mutation(
        id="crossing-told-to-go-from-the-start",
        path="dytiscidae/envs/transitions.py",
        find="        return self.start if i < self.hold_steps else self.target",
        replace="        return self.target",
        defect="the controller observes the target during the hold, so it is never told to stay",
        suites=("test_search::test_a_crossing_is_commanded_and_a_still_machine_makes_none",),
        item="ARCH46 8"),
    Mutation(
        id="crossing-aloft-means-no-contact",
        path="dytiscidae/envs/transitions.py",
        find="            aloft = float(np.clip(r.aloft_fraction, 0.0, 1.0))",
        replace="            aloft = float(np.clip(r.airborne_fraction, 0.0, 1.0))",
        defect="a body floating in water has no contacts and earns 0.300 of water_to_air",
        suites=("test_search::test_a_crossing_is_commanded_and_a_still_machine_makes_none",),
        item="ARCH46 8"),
    Mutation(
        id="crossing-height-counts-the-placement",
        path="dytiscidae/envs/transitions.py",
        find="            height = float(np.clip(r.go_peak_clearance / 0.5, 0.0, 1.0))",
        replace="            height = float(np.clip(r.peak_clearance / 0.5, 0.0, 1.0))",
        defect="the placement gap counts as height, paying a sitting machine a takeoff",
        suites=("test_search::test_an_attempted_takeoff_outscores_never_leaving_the_ground",),
        item="ARCH46 8"),
    Mutation(
        id="crossing-scatter-not-reseated",
        path="dytiscidae/envs/transitions.py",
        find="    reseat_after_scatter(env, kind)\n    r.survivable_entry_speed",
        replace="    r.survivable_entry_speed",
        defect="scatter poses the joints after placement and drops a land start from 0.5 m",
        suites=("test_search::test_an_attempted_takeoff_outscores_never_leaving_the_ground",),
        item="ARCH46 8"),
    Mutation(
        id="water_to_land-starts-dry",
        path="dytiscidae/envs/transitions.py",
        find="        env.data.qpos[2] = -WATER_START_DEPTH\n",
        replace="        env.data.qpos[2] = env._clear_of_terrain(8.0 - back, 0.0, 0.0, gap=0.02)\n",
        defect="the old placement: the machine starts dry on the ramp and is credited for settling in",
        suites=("test_search::test_a_crossing_is_commanded_and_a_still_machine_makes_none",),
        item="ARCH46 8"),
    # --- the ninth instance: still crossings left after 10-03 (2026-10-04) ---
    Mutation(
        id="crossing-air-hold-reads-height-only",
        path="dytiscidae/envs/transitions.py",
        find="            loss = max(self.z0 - self.z_min, e_loss)\n",
        replace="            loss = self.z0 - self.z_min\n",
        defect="a glider coasting on its launch speed holds height for 1.5 s and then "
               "glides in: arch46's still gliders cross air_to_water again",
        suites=("test_search::test_the_bodies_that_crossed_held_still_in_arch46_cross_nothing",),
        item="ARCH46 8"),
    Mutation(
        id="crossing-land-is-any-ground-contact",
        path="dytiscidae/envs/transitions.py",
        find="    if medium_of(env) is not Domain.LAND:\n        return False\n",
        replace="    if medium_of(env) is Domain.LAND:\n        return True\n",
        defect="a float whose root rides above the waterline while its hull rests on the "
               "submerged ramp is on land: arch46's still floats cross water_to_land",
        suites=("test_search::test_the_bodies_that_crossed_held_still_in_arch46_cross_nothing",),
        item="ARCH46 8"),
    Mutation(
        id="crossing-shore-progress-counts-the-hold",
        path="dytiscidae/envs/transitions.py",
        find="                (float(env.root_pos()[0]) - self.x_go) / (SHORE_X - self.x0), 0.0, 1.0))",
        replace="                (float(env.root_pos()[0]) - self.x0) / (SHORE_X - self.x0), 0.0, 1.0))",
        defect="drift during the hold is paid as going: a still amphibian capsizing "
               "shoreward earns 0.136 of a graded water_to_land",
        suites=("test_search::test_the_bodies_that_crossed_held_still_in_arch46_cross_nothing",),
        item="ARCH46 8"),
    Mutation(
        id="crossing-aborted-probe-keeps-its-hold",
        path="dytiscidae/envs/transitions.py",
        find="        r.hold = 0.0 if aborted else self.hold_score()\n",
        replace="        r.hold = self.hold_score()\n",
        defect="a probe that blew up or went flat keeps its hold, so its graded approach "
               "pays the jump: 0.54 to arch46 elite 82 held still",
        suites=("test_search::test_a_crossing_is_commanded_and_a_still_machine_makes_none",),
        item="ARCH46 8"),
    # --- crossings: a body that does not read the command (2026-11-11) -------
    Mutation(
        id="crossing-station-gate-off",
        path="dytiscidae/envs/transitions.py",
        find="        if self.gates:\n            stayed *= float(np.clip((STATION_ZERO - self.hold_drift)",
        replace="        if False:\n            stayed *= float(np.clip((STATION_ZERO - self.hold_drift)",
        defect="a water or land hold reads only the medium, so an open-loop gait that drifts "
               "0.98 m through the hold keeps it",
        suites=("test_physics::test_an_open_loop_body_with_thrust_crosses_nothing",),
        item="P0.2"),
    Mutation(
        id="crossing-arrives-overturned-and-counts",
        path="dytiscidae/envs/transitions.py",
        find="        if self.gates and cross >= 0 and self.upright_at_end(env) <= 0.0:",
        replace="        if False:",
        defect="a body thrown out of the water upside down is credited water_to_air",
        suites=("test_physics::test_an_open_loop_body_with_thrust_crosses_nothing",),
        item="P0.2"),
    Mutation(
        id="crossing-single-path-ignores-auto-reset",
        path="dytiscidae/envs/transitions.py",
        find="    if r.bad_qacc > 0 and not r.failure:\n        r.failure = \"unstable\"\n    cross_step",
        replace="    cross_step",
        defect="run_transition credits a probe MuJoCo reset mid-crossing; the batched path does not",
        suites=("test_physics::test_an_open_loop_body_with_thrust_crosses_nothing",),
        item="P0.2"),
    # --- the water hold, paired (2026-11-12) ----------------------------------
    Mutation(
        id="depth-pair-response-not-read",
        path="dytiscidae/envs/triphibian.py",
        find="                second *= float(np.clip(resp, 0.0, 1.0))\n",
        replace="                pass\n",
        defect="a body that sinks the same way in both halves of a water pair keeps its hold credit",
        suites=("test_physics::test_a_depth_command_is_answerable_both_ways",),
        item="P0.2"),
    Mutation(
        id="depth-pair-antipode-keeps-the-depth",
        path="dytiscidae/envs/tasks.py",
        find='    flip = schedule.domain == "water" and depth_pair()\n',
        replace="    flip = False\n",
        defect="both halves of a water pair are told the same depth, so sinking answers both",
        suites=("test_physics::test_a_depth_command_is_answerable_both_ways",),
        item="P0.2"),
    Mutation(
        id="depth-pair-unmeasured-hold-is-paid",
        path="dytiscidae/envs/triphibian.py",
        find="            else:\n                second = 0.0\n",
        replace="            else:\n                pass\n",
        defect="a hold measured in one half only is paid half its score with no response read",
        suites=("test_physics::test_a_depth_command_is_answerable_both_ways",),
        item="P0.2"),
    # --- the mission verdict (2026-11-11) -------------------------------------
    Mutation(
        id="mission-land-without-weight-on-the-ground",
        path="dytiscidae/envs/mission.py",
        find="                ok = ok and sup is not None and sup >= SUPPORT_PASS\n",
        replace="                pass\n",
        defect="a rotor-borne taxi a few centimetres over the beach holds a land leg",
        suites=("test_physics::test_the_mission_verdict_reads_the_end_of_every_leg",),
        item="P0.3"),
    Mutation(
        id="mission-transition-without-the-hold-before-it",
        path="dytiscidae/envs/mission.py",
        find="        return sum(1 for i in range(1, len(self.held)) if self.held[i - 1] and self.held[i])",
        replace="        return sum(1 for i in range(1, len(self.held)) if self.held[i])",
        defect="a machine that left its leg before the command is credited the transition",
        suites=("test_physics::test_the_mission_verdict_reads_the_end_of_every_leg",),
        item="P0.3"),
    Mutation(
        id="mission-failed-run-keeps-its-transitions",
        path="dytiscidae/envs/mission.py",
        find="        if self.failure:\n            return 0\n",
        replace="",
        defect="a mission MuJoCo reset is credited the transitions before the reset",
        suites=("test_physics::test_the_mission_verdict_reads_the_end_of_every_leg",),
        item="P0.3"),
    Mutation(
        id="a-back-driven-shaft-is-booked-as-work",
        path="dytiscidae/physics/energy.py",
        find="            mech = np.where(raw * om >= 0.0, np.abs(tau * om), self._seal[:n] * np.abs(om))\n",
        replace="            mech = np.abs(tau * om)\n",
        defect="a joint the fluid turns against its motor drains the pack as if the motor did that work",
        suites=("test_physics::test_a_back_driven_shaft_is_not_battery_consumption",), item="P0.10"),
    Mutation(
        id="the-wing-box-is-a-quarter-chord-ahead",
        path="dytiscidae/core/mjcf.py",
        find='"pos": f"{_fmt(0.5*L)} {_fmt(-surface_mid_chord()*c_mean)} 0",',
        replace='"pos": f"{_fmt(0.5*L)} {_fmt(-0.25*c_mean)} 0",',
        defect="a wing's mass and contacts sit a quarter chord ahead of the wing the fluid sees",
        suites=("test_physics::test_a_wing_box_sits_on_the_wing_the_fluid_sees",), item="R4"),
    Mutation(
        id="a-rotor-is-not-a-propulsor",
        path="dytiscidae/core/phenotype.py",
        find="    if not surfaces and not jets and not rotors:\n",
        replace="    if not surfaces and not jets:\n",
        defect="Tier-0 rejects the bare multirotor, the one body that flew under power",
        suites=("test_physics::test_a_bare_rotorcraft_has_a_propulsor",), item="P0.8"),
    Mutation(
        id="anything-is-a-propulsor",
        path="dytiscidae/core/phenotype.py",
        find="    if not surfaces and not jets and not rotors:\n",
        replace="    if False:\n",
        defect="a body with no surface, jet or rotor passes Tier-0",
        suites=("test_physics::test_a_bare_rotorcraft_has_a_propulsor",), item="P0.8"),
    Mutation(
        id="land-is-paid-off-the-ground",
        path="dytiscidae/envs/triphibian.py",
        find="            posture *= float(np.clip(carried, 0.0, 1.0))\n",
        replace="",
        defect="a rotor-borne taxi over the beach is paid as land locomotion",
        suites=("test_physics::test_land_is_weight_on_the_ground",), item="P0.4"),
    Mutation(
        id="the-learner-is-paid-the-null-approach",
        path="dytiscidae/envs/transitions.py",
        find="    return 0.40 * max(float(t.approach) - APPROACH_NULL, 0.0)\n",
        replace="    return 0.40 * float(t.approach)\n",
        defect="a body that reads no command is paid for drifting toward the shore",
        suites=("test_physics::test_the_learner_is_paid_for_part_of_a_crossing",), item="P0.7"),
    Mutation(
        id="the-crossing-stage-reads-every-crossing",
        path="dytiscidae/evolution/curriculum.py",
        find="        best = best_crossing(transitions, transition_names)\n        if best is not None:\n            return best\n",
        replace="",
        defect="one clean crossing of four reads 0.0625 and no cell leaves the crossing stage on it",
        suites=("test_physics::test_one_crossing_can_leave_the_crossing_stage",), item="curriculum"),
    Mutation(
        id="refinement-rejects-a-tie",
        path="dytiscidae/evolution/loop.py",
        find="    if score != best:\n        return score > best\n",
        replace="    return score > best\n",
        defect="refinement cannot move a candidate whose mission reads zero",
        suites=("test_physics::test_one_crossing_can_leave_the_crossing_stage",), item="refinement"),
    Mutation(
        id="ground-support-reads-one-in-the-air",
        path="dytiscidae/envs/triphibian.py",
        find="        return total / (float(self.solver._dry_mass.sum()) * GRAVITY)",
        replace="        return 1.0",
        defect="the weight-on-the-ground reading does not read the ground",
        suites=("test_physics::test_the_mission_verdict_reads_the_end_of_every_leg",),
        item="P0.4"),
    # --- the split controller (2026-11-11) ------------------------------------
    Mutation(
        id="split-body-model-read-off-the-live-pose",
        path="dytiscidae/control/innerloop.py",
        find="    mj, m = env._mj, env.model\n    d = _reference_pose(env)\n",
        replace="    mj, m = env._mj, env.model\n    d = env.data\n    mj.mj_forward(m, d)\n",
        defect="the controller's lever arms carry the rounding of whatever pose the last rollout "
               "left, so the same seed's mission depends on the environment's history",
        suites=("test_physics::test_the_inner_loop_reads_no_position_and_a_zero_action_is_inert",),
        item="P0.5"),
    Mutation(
        id="split-zero-action-is-not-inert",
        path="dytiscidae/control/innerloop.py",
        find='            out[md.istroke] = GAIT["rest"] + float(u[U_POSE]) * (GAIT["stand"] - GAIT["rest"])',
        replace='            out[md.istroke] = GAIT["stand"]',
        defect="the zero action stands the body up, so the u = 0 null is not a still machine",
        suites=("test_physics::test_the_inner_loop_reads_no_position_and_a_zero_action_is_inert",),
        item="P0.5"),
    Mutation(
        id="split-rotors-on-flag-ignored",
        path="dytiscidae/control/innerloop.py",
        find="        if u[U_ON] <= 0.5:\n            return out",
        replace="        if False:\n            return out",
        defect="the inner loop hovers on its own: a law that asks for nothing is carried by the rotors",
        suites=("test_physics::test_the_inner_loop_reads_no_position_and_a_zero_action_is_inert",),
        item="P0.5"),
    Mutation(
        id="split-inner-loop-reads-absolute-position",
        path="dytiscidae/control/innerloop.py",
        find="        hubs = d.xipos[md.rot] - p\n",
        replace="        hubs = d.xipos[md.rot]\n",
        defect="the mixer's lever arms are taken from world positions, so the inner loop "
               "is a different controller at every place on the map",
        suites=("test_physics::test_the_inner_loop_reads_no_position_and_a_zero_action_is_inert",),
        item="P0.5"),
    Mutation(
        id="split-inner-loop-inertia-about-the-world-origin",
        path="dytiscidae/control/innerloop.py",
        find="        com = (mb[:, None] * d.xipos[1:]).sum(0) / float(mb.sum()) - p\n",
        replace="        com = (mb[:, None] * d.xipos[1:]).sum(0) / float(mb.sum())\n",
        defect="the attitude loop's inertia is shifted by the machine's distance from the "
               "world origin, so its gains grow with the square of where it is",
        suites=("test_physics::test_the_inner_loop_reads_no_position_and_a_zero_action_is_inert",),
        item="P0.5"),
    Mutation(
        id="split-memory-not-fed-back",
        path="dytiscidae/control/outer.py",
        find="        self.u, self.mem = u, u[U_MEM:].copy()",
        replace="        self.u, self.mem = u, np.zeros(K)",
        defect="the law never sees its own memory output: the staged water exit cannot "
               "remember it has gone (E0s: 16 water-to-land legs lost in 96 missions)",
        suites=("test_physics::test_the_inner_loop_reads_no_position_and_a_zero_action_is_inert",),
        item="P0.6"),
    Mutation(
        id="split-command-clock-not-restarted",
        path="dytiscidae/control/outer.py",
        find="            self.cmd, self.t_change = cmd, t\n",
        replace="            self.cmd = cmd\n",
        defect="the clock channel counts from the start of the rollout, not from the command",
        suites=("test_physics::test_the_inner_loop_reads_no_position_and_a_zero_action_is_inert",),
        item="P0.6"),
    Mutation(
        id="split-observation-carries-the-along-shore-position",
        path="dytiscidae/control/outer.py",
        find="    o[I_CLR] = clr\n",
        replace="    o[I_CLR] = clr + 1e-3 * float(d.xpos[env.root_body][1])\n",
        defect="a channel leaks where the machine is along the shore, which no sensor in "
               "the list supplies",
        suites=("test_physics::test_the_inner_loop_reads_no_position_and_a_zero_action_is_inert",),
        item="P0.6"),
    Mutation(
        id="split-frozen-command-arm-follows-the-command",
        path="dytiscidae/control/outer.py",
        find="        cmd = self.cmd_first if self.freeze_command else self.cmd\n",
        replace="        cmd = self.cmd\n",
        defect="the command-frozen null is the teacher itself, so it completes missions "
               "and no longer shows that the command is what the law follows",
        suites=("test_physics::test_the_teacher_completes_the_mission_through_the_split",),
        item="P0.6"),
    Mutation(
        id="still-machine-leaves-rotors-spinning",
        path="dytiscidae/envs/triphibian.py",
        find="                off[k] = float(self.cpg.lo[k])\n",
        replace="                pass\n",
        defect="the still machine keeps its rotors at their throttle (the 2026-10-04 "
               "still arm): two water_to_air 'still' crossers were rotor-driven",
        suites=("test_search::test_the_bodies_that_crossed_held_still_in_arch46_cross_nothing",),
        item="ARCH46 8"),
    Mutation(
        id="refit-trigger-reads-a-stale-alias",
        path="dytiscidae/evolution/loop.py",
        find="    start_gen = load_state(state) if getattr(cfg, \"resume\", False) else 0",
        replace="    _stale = state.descriptors\n"
                "    start_gen = load_state(state) if getattr(cfg, \"resume\", False) else 0\n"
                "    if _stale is not None: state.descriptors = _stale",
        defect="the arch24 resume bug: the refit trigger reads descriptors captured "
               "before load_state replaced them, so a resumed run never refits",
        suites=("test_search::test_learned_axes_survive_resume",),
        item="arch24 resume"),
    Mutation(
        id="tier1_5-ignores-the-floor",
        path="dytiscidae/envs/evaluate.py",
        find="    dom = domain or weakest_domain(competences or {}, floor=LEG_COMPETENCE_BAR)",
        replace="    dom = domain or weakest_domain(competences or {})",
        defect="Tier-1.5 runs a medium the design scored 0 in, so its retention "
               "is 0/0 -- arch45, 124 of 147 promotions",
        suites=("test_search::test_a_long_leg_runs_on_promotion_candidates_only",),
        item="ARCH46 2a"),
    Mutation(
        id="tier2-probe-legs-enter-the-mission",
        path="dytiscidae/envs/evaluate.py",
        find="            r.probe_segments[dom.value] = measured_segment(",
        replace="            r.segments[dom.value] = measured_segment(",
        defect="label-only Tier-2 legs land in segments, which fitness scores",
        suites=("test_search::test_tier2_probe_legs_label_without_scoring",),
        item="ARCH46 2b"),
    Mutation(
        id="critic-ignores-probe-legs",
        path="dytiscidae/evolution/critic.py",
        find="    seg = {**(getattr(result, \"probe_segments\", None) or {}),",
        replace="    seg = {**({}),",
        defect="the probe legs run and the critic never reads them",
        suites=("test_search::test_tier2_probe_legs_label_without_scoring",),
        item="ARCH46 2b"),
    Mutation(
        id="critic-unmeasured-medium-is-zero",
        path="dytiscidae/evolution/critic.py",
        find="        [float(seg[k].competence) if k in seg else np.nan for k in CRITIC_TARGETS],",
        replace="        [float(seg[k].competence) if k in seg else 0.0 for k in CRITIC_TARGETS],",
        defect="a medium Tier-2 never ran (legs after a failure) is labelled as "
               "measured zero, teaching that Tier-2 destroys what it never saw",
        suites=("test_search::test_critic_learns_from_a_cheap_score_of_zero",),
        item="critic label"),
    Mutation(
        id="critic-refuses-a-zero-cheap-score",
        path="dytiscidae/evolution/critic.py",
        find="        if features:\n            self.label(np.asarray(features, float), expensive_outcome(result))",
        replace="        if features and features[0] > 1e-4:\n            self.label(np.asarray(features, float), expensive_outcome(result))",
        defect="the arch45 gate: promotions with a zero Tier-1 mission are not "
               "labelled, which dropped 128 of 147 and every Tier-2 success",
        suites=("test_search::test_critic_learns_from_a_cheap_score_of_zero",), item="critic label"),
    Mutation(
        id="critic-exploit-keeps-its-numbers",
        path="dytiscidae/evolution/critic.py",
        find="    if result is None or getattr(result, \"exploit\", \"\"):",
        replace="    if result is None:",
        defect="a Tier-2 exploit is labelled with the scores it faked",
        suites=("test_search::test_critic_learns_from_a_cheap_score_of_zero",), item="critic label"),
    Mutation(
        id="critic-calibrates-in-sample-on-the-residual",
        path="dytiscidae/evolution/critic.py",
        find="            skills[j] = _skill(np.clip(pj, -1.0, 1.0) + cheap, cheap, yj + cheap)",
        replace="            skills[j] = max(_corr(Zj @ W[:, j] + bias[j], yj), 0.0)",
        defect="calibration read on the residual, in sample: -cheap is a feature, "
               "so noise labels look 0.70 calibrated",
        suites=("test_search::test_critic_learns_the_exploit_signature",), item="critic calibration"),
    Mutation(
        id="critic-takes-credit-for-the-cheap-score",
        path="dytiscidae/evolution/critic.py",
        find="    return float(np.clip(_corr(predicted, observed) - max(_corr(cheap, observed), 0.0),",
        replace="    return float(np.clip(_corr(predicted, observed) - 0.0,",
        defect="calibration counts the cheap score's own accuracy as the critic's skill",
        suites=("test_search::test_critic_learns_from_a_cheap_score_of_zero",), item="critic calibration"),
    Mutation(
        id="critic-can-raise-a-score",
        path="dytiscidae/evolution/critic.py",
        find="        shortfall = float(np.clip(-self.predict(features), 0.0, 1.0))",
        replace="        shortfall = float(np.clip(-self.predict(features), -1.0, 1.0))",
        defect="a predicted positive gap raises the cheap score: a second objective",
        suites=("test_search::test_critic_learns_the_exploit_signature",), item="critic bound"),

    # --- device path (IMPL_1010 A0, 2026-10-25) ---------------------------
    Mutation(
        id="device-path-hides-why",
        path="dytiscidae/envs/devroll/__init__.py",
        find='    UNAVAILABLE_REASON = "MJWarp not importable"',
        replace='    UNAVAILABLE_REASON = ""',
        defect="a device stack that does not import reports no reason, so a skip "
               "reads as a refusal with nothing to act on",
        suites=("test_devroll",), item="A0 guard"),
    Mutation(
        id="device-strip-drops-the-fold",
        path="dytiscidae/envs/devroll/fluid_wp.py",
        find="        alpha = _wp.atan2(sin_a, cos_f + T(1e-12))\n        if rev:\n            alpha = -alpha",
        replace="        alpha = _wp.atan2(sin_a, _wp.abs(cos_a) + T(1e-12))",
        defect="the device strip uses the mirror the fold replaced (|cos| with no sign flip): "
               "a reversing stroke gets the same lift in both directions",
        suites=("test_devroll",), item="A1a strip kernel"),
    Mutation(
        id="device-strip-drops-the-camber",
        path="dytiscidae/envs/devroll/fluid_wp.py",
        find="            alpha = alpha + T(2.0) * arc",
        replace="            alpha = alpha + T(0.0) * arc",
        defect="the device strip ignores camber on attached flow, so a cambered section "
               "loses its zero-lift shift",
        suites=("test_devroll",), item="A1a strip kernel"),
    Mutation(
        id="device-strip-keeps-the-shift-under-the-table-law",
        path="dytiscidae/envs/devroll/fluid_wp.py",
        find="        if law == 0:\n            alpha = alpha + T(2.0) * arc",
        replace="        if law >= 0:\n            alpha = alpha + T(2.0) * arc",
        defect="the device strip adds the camber shift on top of tables that carry their own zero-lift angle",
        suites=("test_devroll",), item="table law"),
    Mutation(
        id="device-wagner-skips-the-lag",
        path="dytiscidae/envs/devroll/fluid_wp.py",
        find="        alpha_e[i] = a * (T(1.0) - a1 - a2) + a1 * x0[i] + a2 * x1[i]",
        replace="        alpha_e[i] = a",
        defect="the device attached branch sees the quasi-steady incidence, so a flapping "
               "strip has no circulation lag and the lift is in phase with the stroke",
        suites=("test_devroll",), item="A1a Wagner lag"),
    Mutation(
        id="device-lev-forgets-the-reversal",
        path="dytiscidae/envs/devroll/fluid_wp.py",
        find="                s_trav[i] = _wp.float64(0.0)\n        rev_prev[i] = r",
        replace="        rev_prev[i] = r",
        defect="the device strip never resets its travel or circulation at a reversal of "
               "the chordwise flow, so the LEV and lag carry across half-strokes",
        suites=("test_devroll",), item="A1a Wagner lag"),
    Mutation(
        id="device-added-mass-drops-the-tensor",
        path="dytiscidae/envs/devroll/fluid_wp.py",
        find="            m_add[i] = m_wing * scale",
        replace="            m_add[i] = ca_mean * r * volume[i] * scale",
        defect="a wing's entrained mass is the bluff value, so a flapping strip carries the "
               "same added mass broadside and edge-on (the scalar this project replaced)",
        suites=("test_devroll",), item="A1a added mass"),
    Mutation(
        id="device-medium-ignores-the-blend",
        path="dytiscidae/envs/devroll/fluid_wp.py",
        find="        mu[i] = _wp.pow(mu_air, T(1.0) - f) * _wp.pow(mu_w, f)",
        replace="        mu[i] = mu_w",
        defect="every element is in water viscosity, so an element in the air pays water "
               "skin friction and the Reynolds number collapses",
        suites=("test_devroll",), item="A1a medium"),
    Mutation(
        id="device-buoyancy-ignores-the-submerged-fraction",
        path="dytiscidae/envs/devroll/fluid_wp.py",
        find="        f = F_in[i] + V(T(0.0), T(0.0), buoy * vb[i] * subf[i])",
        replace="        f = F_in[i] + V(T(0.0), T(0.0), buoy * vb[i])",
        defect="every panel floats its full buoyant volume, so an element in the air pays the "
               "water's buoyancy and a dry machine is lifted off the beach",
        suites=("test_devroll",), item="A1a assembly"),
    Mutation(
        id="device-finish-drops-the-weight-cancellation",
        path="dytiscidae/envs/devroll/fluid_wp.py",
        find="        fb_f[b] = fb_f[b] * s + V(T(0.0), T(0.0), m_body[b] * gravity)",
        replace="        fb_f[b] = fb_f[b] * s",
        defect="the weight MuJoCo applies to the entrained fluid is not cancelled, so every "
               "machine carries its added mass as a standing load",
        suites=("test_devroll",), item="A1a assembly"),
    Mutation(
        id="device-finish-limits-the-force-only",
        path="dytiscidae/envs/devroll/fluid_wp.py",
        find="        fb_t[b] = fb_t[b] * s",
        replace="        fb_t[b] = fb_t[b]",
        defect="the limiter scales the force but not the torque, so a clamped machine keeps its "
               "unbounded moments and tumbles on them",
        suites=("test_devroll",), item="A1a assembly"),
    Mutation(
        id="device-entrainment-is-two-sided",
        path="dytiscidae/envs/devroll/fluid_wp.py",
        find="        dm = _wp.max(m_new[b] - m_old[b], T(0.0)) / h",
        replace="        dm = (m_new[b] - m_old[b]) / h",
        defect="shed mass is reacted too, so a surfacing body is pushed out of the water by its "
               "own density blend (the two-sided form ran the eel to 1.1e6 m/s)",
        suites=("test_devroll",), item="A1b entrainment"),
    Mutation(
        id="device-entrainment-swaps-the-velocity",
        path="dytiscidae/envs/devroll/fluid_wp.py",
        find="        fb_f[b] = fb_f[b] - dm * v[b]",
        replace="        fb_f[b] = fb_f[b] - dm * w[b]",
        defect="the entrained momentum is reacted at the angular velocity, so a translating body "
               "gets no linear reaction",
        suites=("test_devroll",), item="A1b entrainment"),
    Mutation(
        id="device-rotor-skipped",
        path="dytiscidae/envs/devroll/scatter_wp.py",
        find='        _wp.launch(K["rotor"], dim=n, inputs=args)',
        replace="        pass",
        defect="the rotor kernel never runs, so a rotorcraft on the device has no thrust, no "
               "drag torque and no damping split, and a quad cannot leave the ground",
        suites=("test_devroll",), item="A1b rotors"),
    Mutation(
        id="device-jets-skipped",
        path="dytiscidae/envs/devroll/scatter_wp.py",
        find='            _wp.launch(K["jets"], dim=n, inputs=[',
        replace='            _wp.launch(K["jets"], dim=0, inputs=[',
        defect="the jet kernel never runs, so a medusa on the device has no thrust and its "
               "bell muscles pump for free",
        suites=("test_devroll",), item="A1b jets"),
    Mutation(
        id="device-induced-flow-frozen",
        path="dytiscidae/envs/devroll/scatter_wp.py",
        find="        w[m] = w[m] + (tgt - w[m]) * a",
        replace="        pass",
        defect="the device inflow never updates, so wings fly with no downwash: the 2D lift "
               "slope with no induced angle, a lifting system with no induced drag",
        suites=("test_devroll",), item="A1b inflow"),
    Mutation(
        id="device-damping-not-compensated",
        path="dytiscidae/envs/devroll/scatter_wp.py",
        find="        qfrc[k] = lb * qvel[k]",
        replace="        pass",
        defect="the damping split goes into dof_damping without its +B qvel compensation, so "
               "the implicit integrator adds a drag B that the fluid never applied",
        suites=("test_devroll",), item="A1b damping"),
    Mutation(
        id="device-damping-ignores-the-surface",
        path="dytiscidae/envs/devroll/scatter_wp.py",
        find="                st = 1",
        replace="                st = 0",
        defect="B is refreshed on its cadence only, so a strip that first wets between "
               "refreshes runs up to three steps of water loads against an air B (ROADMAP AK)",
        suites=("test_devroll",), item="A1b damping"),
    Mutation(
        id="device-added-mass-shared-world",
        path="dytiscidae/envs/devroll/scatter_wp.py",
        find="        body_mass[g] = dry_mass[g] + m_body[g]",
        replace="        body_mass[g - boff[body_world[g]]] = dry_mass[g] + m_body[g]",
        defect="every world's added mass is written at world 0's bodies, so all worlds but one "
               "run on their dry mass and world 0 on whichever world wrote last",
        suites=("test_devroll",), item="A1b added mass"),
    # --- device model and step (IMPL_1010 A2, 2026-10-26) ------------------
    Mutation(
        id="device-model-shared-mass",
        path="dytiscidae/envs/devroll/model_wp.py",
        find='    m = _mjw.put_model(mjm, batch_sizes={"body_mass": nworld, "body_inertia": nworld,',
        replace='    m = _mjw.put_model(mjm, batch_sizes={"body_inertia": nworld,',
        defect="body_mass is one row shared by every world, so each world's added mass "
               "overwrites the others' and W-1 worlds step on another world's mass",
        suites=("test_devroll::test_the_device_model_is_the_cpu_model",), item="A2 model"),
    Mutation(
        id="device-step-callback-order",
        path="dytiscidae/envs/devroll/model_wp.py",
        find="        if gather:\n            self.gather()\n        self.fluid_and_scatter()\n"
             "        if alive is not None:\n            self.hold(alive)\n"
             "        _mjw.step(self.m, self.d)",
        replace="        _mjw.step(self.m, self.d)\n        if gather:\n            self.gather()\n"
                "        self.fluid_and_scatter()\n"
                "        if alive is not None:\n            self.hold(alive)",
        defect="the fluid runs after mjw.step, so every step integrates the previous step's "
               "loads and the fluid reads a state the host path has not reached",
        suites=("test_devroll::test_the_device_step_replays_step_batch",), item="A2 step"),
    Mutation(
        id="device-subtreemass-stays-dry",
        path="dytiscidae/envs/devroll/model_wp.py",
        find='        _wp.launch(make_kernels(self.dtype)["subtree_mass"], dim=self.W, inputs=[\n'
             '            self.nb, self.m.body_parentid, self.m.body_mass, self.m.body_subtreemass])',
        replace="        return",
        defect="body_subtreemass stays at put_model's dry value while body_mass carries the "
               "added mass, so subtree_com lands far from the body and MJWarp's float32 qM "
               "factorisation goes NaN (ray in water, seed 21, 2026-10-26)",
        suites=("test_devroll::test_the_device_subtree_mass_follows_the_added_mass",),
        item="A2 step"),
    Mutation(
        id="device-replay-writes-world-zero-only",
        path="dytiscidae/envs/devroll/model_wp.py",
        find="        xfrc_applied[w, b] = _wp.spatial_vector(",
        replace="        xfrc_applied[0, b] = _wp.spatial_vector(",
        defect="every world's fluid load is written into world 0's xfrc_applied, so the other "
               "worlds fly with no fluid and world 0 with whichever world wrote last",
        suites=("test_devroll::test_the_device_step_replays_step_batch",), item="A2 step"),
    Mutation(
        id="device-damping-reads-due-back",
        path="dytiscidae/envs/devroll/scatter_wp.py",
        find='        _wp.launch(K["wet_stale"], dim=nw, inputs=[\n            self._poff, self._due, pos,',
        replace='        self._due.numpy()\n        _wp.launch(K["wet_stale"], dim=nw, inputs=[\n'
                '            self._poff, self._due, pos,',
        defect="the device step reads the damping's due mask back to the host every step: a "
               "sync per step, and a step that cannot be captured into a graph",
        suites=("test_devroll::test_the_device_step_reads_nothing_back",), item="A2 no sync"),
    Mutation(
        id="device-inflow-sums-every-panel",
        path="dytiscidae/envs/devroll/model_wp.py",
        find="            if is_wing[p] != 0:\n                s = s + F[p]",
        replace="            if True:\n                s = s + F[p]",
        defect="the induced flow is driven by the whole machine's force, bluff hull drag "
               "included, not the lifting system's, so a swimming hull makes downwash",
        suites=("test_devroll::test_the_device_step_replays_step_batch",), item="A2 inflow"),
    Mutation(
        id="device-strip-skips-the-lagged-pass",
        path="dytiscidae/envs/devroll/model_wp.py",
        find="                bf[\"alpha_e\"], bf[\"lev_u\"]])\n            strip(1)",
        replace="                bf[\"alpha_e\"], bf[\"lev_u\"]])\n            pass",
        defect="the device step keeps the quasi-static strip pass, so the Wagner lag and the "
               "LEV travel are computed and never reach the lift",
        suites=("test_devroll::test_the_device_step_replays_step_batch",), item="A2 step"),
    Mutation(
        id="device-kinematics-at-the-frame-origin",
        path="dytiscidae/envs/devroll/fluid_wp.py",
        find="        v_elem[i] = lin_com[b] + _wp.cross(w, p - xipos[b])",
        replace="        v_elem[i] = lin_com[b] + _wp.cross(w, p - xpos[b])",
        defect="the strip's lever arm is measured from the body frame origin while the velocity "
               "is the centre of mass's, the 2026-09-23 bug that ran flapping strips 1.8-3.6x "
               "too fast in U^2 S",
        suites=("test_devroll::test_the_device_step_replays_step_batch",), item="A1a kinematics"),
    Mutation(
        id="device-entrainment-reacts-the-reset",
        path="dytiscidae/envs/devroll/model_wp.py",
        find="_NO_PREVIOUS_MASS = 1.0e30",
        replace="_NO_PREVIOUS_MASS = 0.0",
        defect="the first step after a reset reacts the whole added mass as if it were "
               "entrained in one step: a machine placed in water is kicked to a stop",
        suites=("test_devroll::test_the_device_step_replays_step_batch",), item="A2 entrainment"),
    # --- device controller (IMPL_1010 A3, 2026-10-26) -----------------------
    Mutation(
        id="device-control-obs-drops-task-channels",
        path="dytiscidae/envs/devroll/control_wp.py",
        find="        if k_ph >= 0:\n            q = w * 4 + k_ph",
        replace="        if k_ph >= 99:\n            q = w * 4 + k_ph",
        defect="the six task channels read zero, so the controller is never told whether to "
               "cruise or hold, which heading, or how much height it has lost",
        suites=("test_devroll::test_the_device_controller_is_the_host_controller",),
        item="A3 observation"),
    Mutation(
        id="device-control-obs-gravity-world-frame",
        path="dytiscidae/envs/devroll/control_wp.py",
        find="            obs[o + 6 + k] = -Rw[2, k]",
        replace="            obs[o + 6 + k] = T(0.0) - T(k // 2)",
        defect="the gravity channels are the world-frame (0, 0, -1), so the controller cannot "
               "sense its own attitude",
        suites=("test_devroll::test_the_device_controller_is_the_host_controller",),
        item="A3 observation"),
    Mutation(
        id="device-control-twist-in-the-body-frame",
        path="dytiscidae/envs/devroll/control_wp.py",
        find="        Rt = _wp.transpose(Ri[w])",
        replace="        Rt = _wp.transpose(R[w])",
        defect="the body twist is rotated by xmat, not the inertial frame ximat "
               "mj_objectVelocity uses for a body, so rates and velocities are mixed between "
               "axes on any body whose principal axes are not its frame's",
        suites=("test_devroll::test_the_device_controller_is_the_host_controller",),
        item="A3 observation"),
    Mutation(
        id="device-control-mean-worlds-sample",
        path="dytiscidae/envs/devroll/control_wp.py",
        find="        if sampled[w] != 0:\n            st = _wp.rand_init(",
        replace="        if True:\n            st = _wp.rand_init(",
        defect="the K_m worlds that score at the mean take exploration noise too, so the "
               "archive's scores are those of a noisy controller",
        suites=("test_devroll::test_the_device_controller_is_the_host_controller",),
        item="A3 actor"),
    Mutation(
        id="device-control-skips-normalisation",
        path="dytiscidae/envs/devroll/control_wp.py",
        find="            x = clip((T(f32(obs[w * 33 + k])) - mean[k]) / _wp.sqrt(var[k] + T(1e-8)),",
        replace="            x = clip(T(f32(obs[w * 33 + k])),",
        defect="the actor reads the raw observation, not SharedPolicy.normalise's, so the "
               "device runs a different function from the one PPO trained",
        suites=("test_devroll::test_the_device_actor_is_the_shared_policy",),
        item="A3 actor"),
    Mutation(
        id="device-control-gain-not-applied",
        path="dytiscidae/envs/devroll/control_wp.py",
        find="            if q < n and g != T(1.0):",
        replace="            if q < 0 and g != T(1.0):",
        defect="the gait gain is computed and never scales the amplitude, so the controller "
               "cannot stop or hover (the arch42 wall)",
        suites=("test_devroll::test_the_device_controller_is_the_host_controller",),
        item="A3 decision"),
    Mutation(
        id="device-control-phase-not-continued",
        path="dytiscidae/envs/devroll/control_wp.py",
        find="            psi[w] = psi[w] + _TWO_PI * (f_last[w] - f) * tw",
        replace="            psi[w] = psi[w]",
        defect="a frequency change jumps the stroke phase by 2 pi df t, as the closed form did "
               "before the continuity term (2.5 rad at t = 4 s for 0.1 Hz)",
        suites=("test_devroll::test_the_device_controller_is_the_host_controller",),
        item="A3 CPG"),
    Mutation(
        id="device-control-amplitude-not-clipped",
        path="dytiscidae/envs/devroll/control_wp.py",
        find="            amp = _wp.min(_wp.max(F64(cur[w * P + j]), F64(0.0)),\n"
             "                          _wp.max(span - _wp.abs(off - mid), F64(1e-3)))",
        replace="            amp = F64(cur[w * P + j])",
        defect="CPGParams.clipped's amplitude bound is skipped, so a commanded stroke drives "
               "the joint into its end stop",
        suites=("test_devroll::test_the_device_controller_is_the_host_controller",),
        item="A3 CPG"),
    Mutation(
        id="device-control-clock-in-float32",
        path="dytiscidae/envs/devroll/control_wp.py",
        find="        t[w] = t[w] + dt",
        replace="        t[w] = F64(f32(t[w] + dt))",
        defect="the controller's clock is float32, so 2 pi f t and the task phase carry the "
               "clock's rounding into every angle",
        suites=("test_devroll::test_the_device_controller_is_the_host_controller",),
        item="A3 CPG"),
    Mutation(
        id="device-control-diverged-world-keeps-deciding",
        path="dytiscidae/envs/devroll/control_wp.py",
        find="            diverged[w] = 1\n            active[w] = 0\n            due[w] = 0",
        replace="            diverged[w] = 1",
        defect="a world whose observation is not finite is flagged and goes on deciding on it: "
               "the NaN reaches the actor, as it killed arch43's actor pool",
        suites=("test_devroll::test_the_device_controller_fails_a_non_finite_observation",),
        item="A3 divergence"),
    Mutation(
        id="device-control-contact-in-world-zero",
        path="dytiscidae/envs/devroll/control_wp.py",
        find="            touching[cworld[i]] = 1",
        replace="            touching[0] = 1",
        defect="every world's ground contact is credited to world 0, so a machine on the beach "
               "senses no contact unless it is world 0",
        suites=("test_devroll::test_the_device_controller_senses_mjwarp",), item="A3 sensing"),
    Mutation(
        id="device-control-clearance-ignores-the-beach",
        path="dytiscidae/envs/devroll/control_wp.py",
        find="                ground = _wp.max(ground, (x - shore_x) * slope + shore_z)",
        replace="                ground = ground",
        defect="clearance is measured to the waterline, so a machine resting on the beach "
               "reads as aloft (the 0.75 flight score of a lobbed wingless design)",
        suites=("test_devroll::test_the_device_controller_senses_mjwarp",), item="A3 sensing"),
    Mutation(
        id="device-control-records-the-next-slot",
        path="dytiscidae/envs/devroll/control_wp.py",
        find="                rec_obs[(w * cap + nd) * 33 + k] = obs[ob + k]",
        replace="                rec_obs[(w * cap + _wp.min(nd + 1, cap - 1)) * 33 + k] = obs[ob + k]",
        defect="each decision's observation is recorded one slot late, so the host's log_prob "
               "pairs every action with the next decision's observation",
        suites=("test_devroll::test_the_device_controller_is_the_host_controller",),
        item="A3 record"),
    Mutation(
        id="device-control-reads-due-back",
        path="dytiscidae/envs/devroll/control_wp.py",
        find='        _wp.launch(K["observe"], dim=W, inputs=[',
        replace='        self.due.numpy()\n        _wp.launch(K["observe"], dim=W, inputs=[',
        defect="the controller reads its decision mask back to the host every step: a sync "
               "per step, and a rollout step that cannot be captured into a graph",
        suites=("test_devroll::test_the_device_controller_reads_nothing_back",),
        item="A3 no sync"),
    # --- device air and water segments (IMPL_1010 A4a, 2026-10-26) ----------
    Mutation(
        id="device-rollout-divergence-ignored",
        path="dytiscidae/envs/devroll/rollout_wp.py",
        find="        if code != 0:\n            fail[w] = code",
        replace="        if code != 0 and nv < 0:\n            fail[w] = code",
        defect="the divergence check never flags: MJWarp does not reset a bad qacc, so a "
               "world that blew up is recorded and scored as if it had flown",
        suites=("test_devroll::test_the_device_path_fails_what_diverges_and_pays_nothing_still",), item="A4a divergence"),
    Mutation(
        id="device-rollout-failed-world-keeps-stepping",
        path="dytiscidae/envs/devroll/rollout_wp.py",
        find="            fail[w] = code\n            survived[w] = 0\n            alive[w] = 0\n",
        replace="            fail[w] = code\n            survived[w] = 0\n",
        defect="a world that failed is marked and not frozen: it keeps being stepped and "
               "loaded on its NaN state, which the host never does",
        suites=("test_devroll::test_the_device_path_fails_what_diverges_and_pays_nothing_still",), item="A4a freeze"),
    Mutation(
        id="device-rollout-still-rotor-spins",
        path="dytiscidae/envs/devroll/rollout_wp.py",
        find="                    par = probe.held_still_params()",
        replace="                    par = probe.cpg.base.__class__(amplitude=_np.zeros(probe.cpg.n), "
                "phase=probe.cpg.base.phase, offset=probe.cpg.base.offset, "
                "frequency=probe.cpg.base.frequency)",
        defect="the still machine zeroes stroke amplitude only and leaves every rotor at its "
               "throttle (CLAUDE.md rule 7)",
        suites=("test_devroll::test_the_device_path_fails_what_diverges_and_pays_nothing_still",), item="A4a still machine"),
    Mutation(
        id="device-rollout-pair-without-partner",
        path="dytiscidae/envs/devroll/rollout_wp.py",
        find="                partners[w] = pair_partner_of(allres[index[(k, m, 0)]])",
        replace="                partners[w] = None",
        defect="the second half is scored alone, so motion the command did not choose no "
               "longer cancels against the first half (the antipode and the mirror)",
        suites=("test_devroll::test_the_device_rollout_runs_on_mjwarp",), item="A4a pairs"),
    Mutation(
        id="device-rollout-worlds-share-a-battery",
        path="dytiscidae/envs/devroll/rollout_wp.py",
        find="    e.budget.battery = copy.deepcopy(e.budget.battery)\n",
        replace="",
        defect="the worlds of one phenotype share its Battery object, so every world starts "
               "at the last world's scattered charge",
        suites=("test_devroll::test_the_device_rollout_runs_on_mjwarp",), item="A4a start state"),
    Mutation(
        id="device-rollout-record-drops-silently",
        path="dytiscidae/envs/devroll/control_wp.py",
        find="        if int(made.max(initial=0)) > self.cap:",
        replace="        if False:",
        defect="a world that made more decisions than the record holds returns the first ones "
               "and drops the rest without a word (the 256 cap of A3)",
        suites=("test_devroll::test_the_device_path_fails_what_diverges_and_pays_nothing_still",), item="A4a record cap"),
    Mutation(
        id="device-rollout-counter-on-host",
        path="dytiscidae/envs/devroll/model_wp.py",
        find="            int(InducedFlow.UPDATE_EVERY), self.count, bf[\"inflow_due\"],\n"
             "            self._unsteady_primed])\n",
        replace="            int(InducedFlow.UPDATE_EVERY), self.count, bf[\"inflow_due\"],\n"
                "            self._unsteady_primed])\n"
                "        bf[\"inflow_due\"].fill_(int(int(self.count.numpy()[0]) "
                "% InducedFlow.UPDATE_EVERY == 0))\n",
        defect="the inflow cadence is kept on the host: a read-back every step, and a step "
               "that cannot be captured, or a captured one that replays one step's cadence",
        suites=("test_devroll::test_the_device_path_fails_what_diverges_and_pays_nothing_still",), item="A4a counters"),
    Mutation(
        id="device-rollout-rearm-keeps-the-added-mass",
        path="dytiscidae/envs/devroll/model_wp.py",
        find="        self.hold(self._all_held)\n        _mjw.forward(self.m, self.d)",
        replace="        _mjw.forward(self.m, self.d)",
        defect="a re-armed world's first forward runs at the last segment's added mass and "
               "loads, so its subtree_com, and the first step, differ from a fresh world's",
        suites=("test_devroll::test_the_device_path_fails_what_diverges_and_pays_nothing_still",), item="A4a reset"),
    Mutation(
        id="device-rollout-contacts-uncounted",
        path="dytiscidae/envs/devroll/rollout_wp.py",
        find="            _wp.atomic_add(seen, w, 1)",
        replace="            _wp.atomic_add(seen, w, 0)",
        defect="no contact is ever counted, so an air or water segment that touched the "
               "ground (T9) is reported clean",
        suites=("test_devroll::test_the_device_path_fails_what_diverges_and_pays_nothing_still",), item="A4a contacts"),
    Mutation(
        id="device-rollout-overflow-ignored",
        path="dytiscidae/envs/devroll/rollout_wp.py",
        find="        elif overflow[w] != 0:",
        replace="        elif overflow[w] < 0:",
        defect="MJWarp's overflow flags are not read, so a world whose constraints or "
               "contacts were dropped is scored on the truncated physics",
        suites=("test_devroll::test_the_device_path_fails_what_diverges_and_pays_nothing_still",), item="A4a overflow"),
    # --- device path against both host paths (IMPL_1010 A5, 2026-10-26) -----
    Mutation(
        id="device-agreement-task-from-wrong-seed",
        path="dytiscidae/envs/devroll/rollout_wp.py",
        find="    task = schedule_for(dom, _np.random.default_rng(task_seed(ss)))",
        replace="    task = schedule_for(dom, _np.random.default_rng(task_seed(int(seed))))",
        defect="each device world's task is drawn from the eval seed instead of the medium's "
               "scatter seed, so the device faces a different command from the host's",
        suites=("test_devroll_agreement::test_the_device_path_agrees_with_both_evaluation_paths",),
        item="A5 (iv)"),
    Mutation(
        id="device-agreement-scores-the-first-half",
        path="dytiscidae/envs/devroll/rollout_wp.py",
        find="                row[m] = b if a.survived else a",
        replace="                row[m] = a",
        defect="a draw's medium score is the first half alone, not the pair (the antipode in "
               "water, the mirror in air), so motion the command did not choose is paid",
        suites=("test_devroll_agreement::test_the_device_path_agrees_with_both_evaluation_paths",),
        item="A5 score"),
    # --- GRPO for the shared policy (ROADMAP N, 2026-10-03) ---------------
    Mutation(
        id="grpo-advantage-across-the-whole-batch",
        path="dytiscidae/learning/grpo.py",
        find="        members.setdefault(k, []).append(i)",
        replace="        members.setdefault(0, []).append(i)",
        defect="the group baseline is the whole batch's mean and spread, so a "
               "body's luck is back in the advantage and GRPO is a worse PPO",
        suites=("test_ppo",), item="N group advantage"),
    Mutation(
        id="grpo-group-ignores-the-segment-kind",
        path="dytiscidae/learning/grpo.py",
        find="            by.setdefault((t.group, t.tag), []).append(t)",
        replace="            by.setdefault((t.group, \"\"), []).append(t)",
        defect="a body's water competence is compared with its crossing quality",
        suites=("test_ppo",), item="N group key"),
    Mutation(
        id="grpo-std-floor-removed",
        path="dytiscidae/learning/grpo.py",
        find="STD_EPS = 0.05\n\n\ndef group_advantages",
        replace="STD_EPS = 0.0\n\n\ndef group_advantages",
        defect="float noise in a group that did nothing is stretched to a unit "
               "advantage, and a group of identical returns divides 0 by 0",
        suites=("test_ppo",), item="N group floor"),
    Mutation(
        id="grpo-rows-renormalised-with-the-batch",
        path="dytiscidae/learning/ppo.py",
        find="            adv = torch.cat([(a_ord - a_ord.mean()) / (a_ord.std() + 1e-8),\n"
             "                             adv[n_ord:]])",
        replace="            adv = (adv - adv.mean()) / (adv.std() + 1e-8)",
        defect="a mixed update standardises the group rows with the ordinary "
               "ones, adding a different kind of number's mean and scale back",
        suites=("test_ppo",), item="N mixed batch"),
    Mutation(
        id="return-split-drops-the-discount",
        path="dytiscidae/learning/ppo.py",
        find="            p[2] += float(disc @ term)\n",
        replace="            p[2] += float(term.sum())\n",
        defect="the terminal part of the reported return is undiscounted, so the "
               "shaping share N10 reads is computed against the wrong denominator",
        suites=("test_ppo::test_the_return_splits_into_shaping_and_terminal",),
        item="N10 return split"),
    Mutation(
        id="return-split-omits-shaping",
        path="dytiscidae/learning/ppo.py",
        find="            shp = rew - term\n",
        replace="            shp = np.zeros(n)\n",
        defect="the reported shaping part is always zero, so N10 would read the "
               "learner as pure competence whatever the shaping does",
        suites=("test_ppo::test_the_return_splits_into_shaping_and_terminal",),
        item="N10 return split"),
    Mutation(
        id="grpo-rollouts-leak-into-the-archive",
        path="dytiscidae/evolution/loop.py",
        find="    del results                      # learning-only: no score leaves this function",
        replace="    for _k, _r in enumerate(results):\n"
                "        _ph, _res, _ct = evaluated[chosen[groups[_k]]]\n"
                "        _place(state, _ph.genome, _ph, _r, _ct, None, [\"grpo\"])",
        defect="the learning-only rollouts are filed as candidates, so a lucky "
               "exploration sample can become an elite's score",
        suites=("test_search::test_grpo_rollouts_never_reach_the_archive",),
        item="N learning-only"),
    Mutation(
        id="grpo-rollouts-count-as-evaluations",
        path="dytiscidae/evolution/loop.py",
        find="    del results                      # learning-only: no score leaves this function",
        replace="    state.evaluated += len(results)",
        defect="the learning-only rollouts advance the evaluation counter, which "
               "names genomes and sets the identification cadence",
        suites=("test_search::test_grpo_rollouts_never_reach_the_archive",),
        item="N learning-only"),
    Mutation(
        id="grpo-pool-drops-the-group-ids",
        path="dytiscidae/envs/actors.py",
        find="                kw[\"groups\"] = [kwargs[\"groups\"][i] for i in idx]",
        replace="                pass",
        defect="a body split across two shards comes back ungrouped, so its "
               "trajectories are dropped from GRPO and the stage buys nothing",
        suites=("test_search::test_grpo_group_ids_survive_the_shard_split",),
        item="N pool"),

    # --- A6: K-draw scoring on the device (IMPL_1010) -----------------------
    Mutation(
        id="device-kdraw-reeval-replaces-the-draws",
        path="dytiscidae/evolution/loop.py",
        find="    merged = add_draw_stats(held, fresh)\n",
        replace="    merged = fresh\n",
        defect="a re-evaluation overwrites the elite's draw_stats with its own k_mean draws "
               "instead of adding to them, so the score is the latest k_mean draws",
        suites=("test_search::test_device_scores_are_pooled_draw_means",), item="A6 pooled mean"),
    Mutation(
        id="device-kdraw-places-on-the-first-draws",
        path="dytiscidae/evolution/loop.py",
        find="    pooled = pooled_result(result, merged)\n",
        replace="    pooled = pooled_result(result, held)\n",
        defect="obj[0] and fitness stay on the candidate's first k_mean draws, ignoring "
               "every re-evaluation, so a lucky incumbent holds its cell",
        suites=("test_search::test_device_scores_are_pooled_draw_means",), item="A6 pooled mean"),
    Mutation(
        id="device-kdraw-pool-miscounts",
        path="dytiscidae/evolution/loop.py",
        find='        out[m] = {"n": int(x["n"]) + int(y["n"]), "sum": float(x["sum"]) + float(y["sum"]),',
        replace='        out[m] = {"n": int(y["n"]), "sum": float(x["sum"]) + float(y["sum"]),',
        defect="pooling adds the sums but keeps the newer count, so the pooled mean is "
               "inflated by every re-evaluation",
        suites=("test_search::test_device_scores_are_pooled_draw_means",), item="A6 pooled mean"),
    Mutation(
        id="device-kdraw-reeval-not-resettled",
        path="dytiscidae/evolution/loop.py",
        find="    removed = state.archive.rescore(elite, sc[\"fit\"], sc[\"obj\"], sc[\"at_floor\"], meta)\n",
        replace="    removed = []\n    elite.meta.update(meta)\n",
        defect="a re-evaluation records the draws but never re-scores or re-places the "
               "elite, so its fitness stays its first k_mean draws'",
        suites=("test_search::test_device_scores_are_pooled_draw_means",), item="A6 re-evaluation"),
    Mutation(
        id="device-feed-drops-the-tanh-jacobian",
        path="dytiscidae/learning/ppo.py",
        find="        logp = base.log_prob(u_t).sum(-1) - torch.log1p(-a.pow(2) + 1e-6).sum(-1)\n",
        replace="        logp = base.log_prob(u_t).sum(-1)\n",
        defect="the device feed's logp omits the tanh Jacobian, so the ratio PPO clips is wrong for every banked decision",
        suites=("test_ppo::test_a_device_segment_becomes_the_trajectory_the_collector_banks",), item="A6 PPO feed"),
    Mutation(
        id="device-kdraw-enters-on-draw-zero",
        path="dytiscidae/evolution/loop.py",
        find="        pooled = pooled_result(results[j], stats)\n",
        replace="        pooled = pooled_result(results[j], result_draw_stats(results[j]))\n",
        defect="a candidate enters on its batched draw 0 and the device draws are ignored",
        suites=("test_search::test_device_scores_are_pooled_draw_means",), item="A6 pooled mean"),
    Mutation(
        id="device-kdraw-mean-takes-the-sampled-draws",
        path="dytiscidae/envs/devroll/rollout_wp.py",
        find="        return draw_stats([float(d[medium].competence) for d in self.draws[:self.k_mean]])",
        replace="        return draw_stats([float(d[medium].competence) for d in self.draws])",
        defect="the k_sampled draws (policy noise on) enter the pooled mean",
        suites=("test_devroll::test_device_draws_pool_only_the_mean_draws",),
        item="A6 pooled mean"),
    Mutation(
        id="cop-ignores-reversed-flow",
        path="dytiscidae/physics/fluid.py",
        find="            x_geo = np.where(rev, 1.0 - x_cp, x_cp)\n",
        replace="            x_geo = x_cp\n",
        defect="flow over the trailing edge puts the centre of pressure where the "
               "leading edge's would be, so a reversing stroke pitches the wrong way",
        suites=("test_physics::test_centre_of_pressure_moves_aft_when_the_flow_separates",),
        item="pitching moment"),
    Mutation(
        id="wetting-entrainment-reacts-standing-water",
        path="dytiscidae/physics/fluid.py",
        find="                              np.maximum(1.0 - self._prev_rho / rho, 0.0) * m_add)\n",
        replace="                              np.maximum(1.0 - self._prev_rho / rho, 1.0) * m_add)\n",
        defect="the wetting mode reacts a submerged strip's whole added mass every step, "
               "not only the water that arrived",
        suites=("test_physics::test_wetting_entrainment_reacts_water_arriving_not_the_flow_turning",),
        item="entrainment"),
    Mutation(
        id="section-drag-is-skin-friction",
        path="dytiscidae/physics/fluid.py",
        find="        cd = (1.0 - w) * cd_t + w * (skin_friction_cd(re) + cn * sa * sa) \\\n",
        replace="        cd = (1.0 - w) * skin_friction_cd(re) + w * (skin_friction_cd(re) + cn * sa * sa) \\\n",
        defect="a measured section's profile drag is thrown away for a laminar flat plate's",
        suites=("test_physics::test_a_measured_section_replaces_the_default_law_where_it_was_measured",),
        item="section polar"),
    Mutation(
        id="section-ignores-the-upper-side",
        path="dytiscidae/physics/fluid.py",
        find="            up = np.sign(p.camber)\n",
        replace="            up = np.ones(p.n)\n",
        defect="the mirrored wing's section is flown upside down",
        suites=("test_physics::test_a_measured_section_replaces_the_default_law_where_it_was_measured",),
        item="section polar"),
    Mutation(
        id="section-drag-extend-is-flat",
        path="dytiscidae/physics/fluid.py",
        find="                    cd_t = cd_t + d_end * (np.clip(ae, hi, stall) - hi)\n",
        replace="                    cd_t = cd_t + 0.0 * d_end\n",
        defect="a section's extended drag holds its last value instead of following the table's end slope",
        suites=("test_physics::test_a_sections_drag_can_follow_its_table_to_the_lifts_peak",),
        item="section polar"),
    Mutation(
        id="section-drag-stalls-before-the-lift",
        path="dytiscidae/physics/fluid.py",
        find="                stall = np.maximum(peak, hi)\n",
        replace="                stall = hi + 0.0 * peak\n",
        defect="extend and hold go over to cl tan a from the drag table's end, before the lift has peaked",
        suites=("test_physics::test_a_sections_drag_can_follow_its_table_to_the_lifts_peak",),
        item="section polar"),
    Mutation(
        id="plate-stall-has-no-plateau",
        path="dytiscidae/physics/fluid.py",
        find="        plate = np.where(a < 0.25 * np.pi, np.maximum(plate, (1.0 - lev) * t * plateau), plate)\n",
        replace="        plate = plate + 0.0 * plateau\n",
        defect="a stalled thin plate falls straight to the flat plate's CN sin a cos a",
        suites=("test_physics::test_the_plate_stall_law_is_opt_in_and_reads_the_thin_plate_table",),
        item="plate stall law"),
    Mutation(
        id="plate-stall-camber-lift-is-theory",
        path="dytiscidae/physics/fluid.py",
        find="        shift = 2.0 * arc * (camber_lift_factor(re) if law == \"plate\" else 1.0)\n",
        replace="        shift = 2.0 * arc\n",
        defect="the plate law keeps thin-airfoil theory's full camber lift at every Reynolds number",
        suites=("test_physics::test_the_plate_stall_law_is_opt_in_and_reads_the_thin_plate_table",),
        item="plate stall law"),
    Mutation(
        id="plate-stall-limit-ignores-camber",
        path="dytiscidae/physics/fluid.py",
        find="    f = np.where(np.asarray(alpha) * camber >= 0.0, np.abs(camber), 0.0)\n",
        replace="    f = 0.0 * np.abs(np.asarray(alpha) * camber)\n",
        defect="a cambered plate's lift limit and plateau are the flat plate's",
        suites=("test_physics::test_the_plate_stall_law_is_opt_in_and_reads_the_thin_plate_table",),
        item="plate stall law"),
    Mutation(
        id="table-law-ignores-camber",
        path="dytiscidae/physics/fluid.py",
        find='    share = np.minimum(np.abs(camber) / T.CAMBER, 1.0)\n',
        replace='    share = 0.0 * np.abs(camber)\n',
        defect="every strip reads the flat plate whatever its camber",
        suites=("test_physics::test_the_table_law_reads_two_measured_thin_sections",),
        item="table law"),
    Mutation(
        id="table-law-arc-side-ignored",
        path="dytiscidae/physics/fluid.py",
        find='    up = np.where(camber < 0.0, -1.0, 1.0)\n',
        replace='    up = np.ones_like(camber)\n',
        defect="an arc turned over still lifts as if its convex side were up",
        suites=("test_physics::test_the_table_law_reads_two_measured_thin_sections",),
        item="table law"),
    Mutation(
        id="table-law-reynolds-neighbours-swapped",
        path="dytiscidae/physics/fluid.py",
        find='        return (1.0 - t) * row(j) + t * row(j + 1)\n',
        replace='        return (1.0 - t) * row(j + 1) + t * row(j)\n',
        defect="between two measured Reynolds numbers the law reads towards the wrong one",
        suites=("test_physics::test_the_table_law_reads_two_measured_thin_sections",),
        item="table law"),
    Mutation(
        id="table-law-friction-offset-dropped",
        path="dytiscidae/physics/fluid.py",
        find='    off = cf - skin_friction_cd(np.clip(re, T.RE_NODES[0], T.RE_NODES[-1]))\n',
        replace='    off = 0.0 * cf\n',
        defect="outside the measured Reynolds numbers the drag does not move with the friction",
        suites=("test_physics::test_the_table_law_reads_two_measured_thin_sections",),
        item="table law"),
    Mutation(
        id="table-law-flat-plate-not-odd",
        path="dytiscidae/physics/fluid.py",
        find='    side = np.where(a < 0.0, -1.0, 1.0)\n',
        replace='    side = np.ones_like(a)\n',
        defect="the flat plate leaves its table differently below zero incidence than above",
        suites=("test_physics::test_the_table_law_reads_two_measured_thin_sections",),
        item="table law"),
    Mutation(
        id="table-law-keeps-the-camber-shift",
        path="dytiscidae/physics/fluid.py",
        find='            shift = np.zeros(p.n)        # the measured tables carry their own zero-lift angle\n',
        replace='            shift = 2.0 * arc\n',
        defect="the solver adds thin-airfoil theory's camber shift on top of tables that already carry it",
        suites=("test_physics::test_the_table_law_reads_two_measured_thin_sections",),
        item="table law"),
    Mutation(
        id="table-law-flat-plate-drag-is-friction",
        path="tools/bake_thin_plate.py",
        find='        cd[0, j] = skin_friction_cd(np.array([re_]))[0] + half * np.tan(a)\n',
        replace='        cd[0, j] = skin_friction_cd(np.array([re_]))[0] + 0.0 * half\n',
        defect="the flat plate is baked with no pressure drag",
        suites=("test_physics::test_the_table_law_reads_two_measured_thin_sections",),
        item="table law"),
    Mutation(
        id="camber-moment-ignores-reversal",
        path="dytiscidae/physics/fluid.py",
        find="        arc = np.where(rev, -p.camber, p.camber)\n",
        replace="        arc = p.camber\n",
        defect="a cambered strip's pitching moment keeps its sign when the flow comes over the trailing edge",
        suites=("test_physics::test_a_cambered_strip_carries_its_own_pitching_moment",),
        item="camber moment"),
    Mutation(
        id="camber-moment-survives-stall",
        path="dytiscidae/physics/fluid.py",
        find="            tau_cm = np.where(is_wing, (1.0 - w_st) * (1.0 - lev) * np.pi * arc * q * p.chord * p.area,\n",
        replace="            tau_cm = np.where(is_wing, np.pi * arc * q * p.chord * p.area,\n",
        defect="the attached-flow pitching moment of a cambered strip is applied in separated flow too",
        suites=("test_physics::test_a_cambered_strip_carries_its_own_pitching_moment",),
        item="camber moment"),
    Mutation(
        id="section-lift-run-ignored",
        path="dytiscidae/physics/fluid.py",
        find="            cl_t = (1.0 - past) * cl_t + past * cl_l\n",
        replace="            cl_t = cl_t\n",
        defect="a stalled section's measured lift is not used past the drag table",
        suites=("test_physics::test_a_measured_section_replaces_the_default_law_where_it_was_measured",),
        item="section polar"),
    Mutation(
        id="section-stalled-drag-is-skin-friction",
        path="dytiscidae/physics/fluid.py",
        find="            cd_n = skin_friction_cd(re) + np.maximum(cl_l, 0.0) * np.tan(np.clip(ae, 0.0, self.PLATE_BY))\n",
        replace="            cd_n = skin_friction_cd(re) + 0.0 * cl_l\n",
        defect="a stalled section keeps its measured lift and pays no pressure drag for it",
        suites=("test_physics::test_a_measured_section_replaces_the_default_law_where_it_was_measured",),
        item="section polar"),
    Mutation(
        id="section-plate-handover-late",
        path="dytiscidae/physics/fluid.py",
        find="    PLATE_BY = np.radians(30.0)\n",
        replace="    PLATE_BY = np.radians(45.0)\n",
        defect="a stalled section holds its last measured lift to 45 deg",
        suites=("test_physics::test_a_measured_section_replaces_the_default_law_where_it_was_measured",),
        item="section polar"),
    Mutation(
        id="pitch-damping-pushes",
        path="dytiscidae/physics/fluid.py",
        find="            k_rd = np.where(is_wing, -0.5 * rho",
        replace="            k_rd = np.where(is_wing, 0.5 * rho",
        defect="the strip's pitch is driven, not damped, by its own rotation",
        suites=("test_physics::test_centre_of_pressure_moves_aft_when_the_flow_separates",),
        item="pitching moment"),
)


# --------------------------------------------------------------------------


def copy_tree(dest: Path) -> None:
    """Every tracked file, including uncommitted edits to tracked files, and every
    untracked file git does not ignore: a new module is mutation-tested before
    its first commit (2026-10-26: without it, every mutation of a new
    ``rollout_wp.py`` was "MISAPPLIED" and the suite, missing the module, read
    as catching the others)."""
    names = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others",
                            "--exclude-standard"],
                           capture_output=True, check=True).stdout
    dest.mkdir(parents=True, exist_ok=True)
    tar = subprocess.Popen(
        ["tar", "--null", "-T", "-", "-cf", "-"], cwd=ROOT,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    untar = subprocess.Popen(["tar", "-xf", "-", "-C", str(dest)],
                             stdin=tar.stdout)
    tar.stdout.close()
    tar.stdin.write(names)
    tar.stdin.close()
    untar.communicate()
    if untar.returncode:                                     # pragma: no cover
        raise RuntimeError("copying the tree failed")
    # The compiled GPU kernel is untracked, so the copy above leaves it behind,
    # and without it every test that drives the batched evaluator *skips* --
    # which exits 0, which this harness reads as "no suite failed".  A mutant
    # in the batched path therefore survived every run for a reason that had
    # nothing to do with the tests: they never ran.  Link it in, read-only use.
    # Its freshness is still checked against the copy's own `mojo/src`.
    build = ROOT / "mojo" / "build"
    if build.exists() and not (dest / "mojo" / "build").exists():
        (dest / "mojo").mkdir(parents=True, exist_ok=True)
        os.symlink(os.path.realpath(build), dest / "mojo" / "build")


def apply_mutation(tree: Path, m: Mutation) -> str:
    """Apply it, or return why it could not be applied exactly once."""
    p = tree / m.path
    if not p.exists():
        return f"{m.path} does not exist"
    text = p.read_text(encoding="utf-8")
    n = text.count(m.find)
    if n != 1:
        return f"the target text appears {n} times in {m.path}, expected 1"
    p.write_text(text.replace(m.find, m.replace), encoding="utf-8")
    return ""


def static_problems(mutations=None, root: Path = ROOT) -> list:
    """(id, problem) for every mutation that cannot apply exactly once or names no test."""
    import ast
    out, defs = [], {}
    for m in (MUTATIONS if mutations is None else mutations):
        p = root / m.path
        n = p.read_text(encoding="utf-8").count(m.find) if p.exists() else -1
        if n != 1:
            out.append((m.id, f"the target text appears {n} times in {m.path}, expected 1"))
        for suite in m.suites:
            module, _, func = suite.partition("::")
            f = root / "tests" / f"{module}.py"
            if module not in defs:
                defs[module] = ({d.name for d in ast.parse(f.read_text(encoding="utf-8")).body
                                 if isinstance(d, ast.FunctionDef)} if f.exists() else None)
            if defs[module] is None or (func and func not in defs[module]):
                out.append((m.id, f"names {suite}, which does not exist"))
    return out


def suite_status(rc: int, out: str) -> str:
    """What one suite run says about a mutant: caught, passed, NOT RUN or TIMEOUT."""
    if rc == 124 and out.startswith("timed out"):
        return "TIMEOUT"
    if rc == 3:
        return "NOT RUN"
    return "caught" if rc != 0 else "passed"


#: Driver for ``module::function``.  The suites keep their failures in a module
#: -level ``FAILURES`` list and print through ``check``, so one function can be
#: run on its own by importing the module and reading that list afterwards.
_ONE_FUNCTION = """
import importlib.util, sys, traceback
sys.path.insert(0, {tree!r})
# By path, not by package: tests/ has no __init__.py, so it is not importable
# as `tests.<module>` and pretending otherwise fails before the mutation is
# ever exercised -- which would read as a survivor.
spec = importlib.util.spec_from_file_location(
    "suite_under_test", {tree!r} + "/tests/{module}.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
before = len(getattr(mod, "FAILURES", []))
skipped0 = len(getattr(mod, "SKIPPED", []))
try:
    getattr(mod, "{func}")()
except Exception:
    traceback.print_exc()
    raise SystemExit(1)
fails = getattr(mod, "FAILURES", [])[before:]
if fails:
    print("[FAIL] " + "; ".join(fails))
    raise SystemExit(1)
if len(getattr(mod, "SKIPPED", [])) > skipped0:
    print("[NOT RUN] " + "; ".join(getattr(mod, "SKIPPED", [])[skipped0:]))
    raise SystemExit(3)
raise SystemExit(0)
"""


#: Per-suite wall-clock limits.  `test_search` takes ~25 min with the GPU
#: kernel present, so a flat 900 s ended every run of it early -- see
#: ``evaluate`` for why that used to be reported as a catch.
SUITE_TIMEOUT = {"test_search": 3600,
                 # A5: three 8 s arms of 64 draws each (predicted 40 min, IMPL_1010)
                 "test_devroll_agreement::test_the_device_path_agrees_with_both_evaluation_paths": 7200,
                 # three flights of a machine built whole at 12 cells: 6 min on a processor of its own, 13 beside two other jobs (2026-12-29)
                 "test_turn3::test_a_machine_built_whole_flies_free_about_every_axis_and_goes_to_the_side_it_is_sent": 3600}


def run_suite(tree: Path, suite: str, timeout: int | None = None) -> tuple:
    """(returncode, stdout+stderr).  Same invocation a contributor uses.

    ``module::function`` runs one test function instead of the whole file.
    That exists because two suites here -- ``test_physics`` and ``test_search``
    -- stop partway on a machine with no GPU fluid extension, and without this
    every mutation in the code they cover would be reported as surviving when
    what actually happened is that the check never ran.  "Not run" and "did not
    catch it" are different results and this is what keeps them apart.
    """
    env = dict(os.environ, PYTHONPATH=str(tree), MUJOCO_GL="disable")
    if "::" in suite:
        module, func = suite.split("::", 1)
        script = _ONE_FUNCTION.format(tree=str(tree), module=module, func=func)
        cmd = [PYTHON, "-c", script]
    else:
        cmd = [PYTHON, str(tree / "tests" / f"{suite}.py")]
    try:
        out = subprocess.run(cmd, cwd=str(tree), env=env, capture_output=True,
                             text=True, timeout=timeout or SUITE_TIMEOUT.get(suite, 900))
        return out.returncode, (out.stdout or "") + (out.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout or SUITE_TIMEOUT.get(suite, 900)}s"


def failing_checks(output: str) -> list:
    return [ln.strip() for ln in output.splitlines() if "[FAIL]" in ln]


def evaluate(m: Mutation, workdir: Path) -> Result:
    t0 = time.time()
    tree = workdir / m.id
    copy_tree(tree)
    problem = apply_mutation(tree, m)
    if problem:
        return Result(m, "MISAPPLIED", detail=problem,
                      seconds=time.time() - t0)

    for suite in m.suites:
        rc, out = run_suite(tree, suite)
        # A suite that ran out of time failed nothing: it is evidence of
        # neither outcome.  A function that skipped (rc 3) never ran.
        st = suite_status(rc, out)
        if st == "TIMEOUT":
            return Result(m, "TIMEOUT", by=suite, detail=out,
                          seconds=time.time() - t0)
        if st == "NOT RUN":
            return Result(m, "NOT RUN", by=suite, detail=out.strip()[-160:],
                          seconds=time.time() - t0)
        if st == "caught":
            fails = failing_checks(out)
            detail = fails[0] if fails else out.strip().splitlines()[-1][:160]
            return Result(m, "caught", by=suite, detail=detail,
                          seconds=time.time() - t0, failing_checks=fails)
    return Result(m, "SURVIVED",
                  detail="no named suite failed: " + ", ".join(m.suites),
                  seconds=time.time() - t0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", default="", help="run mutations whose id contains this")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--json", default="", help="write results here")
    ap.add_argument("--check", action="store_true",
                    help="static check only: every mutation applies once and names a test")
    args = ap.parse_args(argv)

    chosen = [m for m in MUTATIONS if args.only in m.id]
    if args.check:
        problems = static_problems(chosen)
        for mid, why in problems:
            print(f"  {mid}: {why}")
        print(f"static check: {len(chosen)} mutations, {len(problems)} problems")
        return 1 if problems else 0
    if args.list:
        for m in chosen:
            print(f"{m.id:42} {m.path:34} {m.item}")
        return 0
    if not chosen:
        print(f"no mutation matches {args.only!r}")
        return 1

    print(f"{len(chosen)} mutations, each on its own copy of the tree\n")
    workdir = Path(tempfile.mkdtemp(prefix="dyt-mutate-"))
    results = []
    try:
        for m in chosen:
            r = evaluate(m, workdir)
            results.append(r)
            mark = {"caught": "caught  ", "SURVIVED": "SURVIVED",
                    "MISAPPLIED": "MISAPPLD", "ERROR": "ERROR   ",
                    "TIMEOUT": "TIMEOUT ", "NOT RUN": "NOT RUN "}[r.status]
            where = f" by {r.by}" if r.by else ""
            print(f"  [{mark}] {m.id:42} {r.seconds:5.1f}s{where}")
            if r.status == "caught":
                print(f"             {r.detail[:150]}")
            elif r.status != "caught":
                print(f"             {r.detail[:150]}")
            # Free the copy as we go: 24 trees is a lot of disk.
            shutil.rmtree(workdir / m.id, ignore_errors=True)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    caught = sum(1 for r in results if r.status == "caught")
    survived = [r for r in results if r.status == "SURVIVED"]
    bad = [r for r in results if r.status in ("MISAPPLIED", "ERROR", "TIMEOUT", "NOT RUN")]

    print("\n" + "=" * 70)
    print(f"caught {caught}/{len(results)}"
          + (f", {len(survived)} SURVIVED" if survived else "")
          + (f", {len(bad)} could not be applied" if bad else ""))
    for r in survived:
        print(f"  SURVIVED  {r.mutation.id}: {r.mutation.defect}")
    for r in bad:
        print(f"  {r.status}  {r.mutation.id}: {r.detail}")

    if args.json:
        Path(args.json).write_text(json.dumps(
            [{"id": r.mutation.id, "path": r.mutation.path,
              "defect": r.mutation.defect, "item": r.mutation.item,
              "status": r.status, "by": r.by, "detail": r.detail,
              "seconds": round(r.seconds, 2)} for r in results],
            indent=2) + "\n")
        print(f"\nwrote {args.json}")

    # A survivor is a reportable hole, not a crash; a misapplied mutation, or a
    # suite that ran out of time, is a broken measurement and must be loud.
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
