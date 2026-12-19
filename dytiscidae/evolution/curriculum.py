"""Staged evaluation: learn one medium, then a crossing, then the chain.

Why staging, and why it is not the fidelity cascade
---------------------------------------------------
There is already a cascade in this project -- Tier 0 analytic, Tier 1 short
episodes, Tier 2 full mission -- but that is a *fidelity* ladder.  Every tier
asks the same question, more or less accurately, and the question is always the
whole mission.

This is a *difficulty* ladder, which is a different axis.  Its stages ask
genuinely different questions, and a design that cannot answer the first is
never asked the last.

The reason is the shape of the reward.  Mission fraction is built on
``min(competences)`` times a transition term, so a design that is superb in
water and cannot leave it scores essentially zero -- the same essentially zero
as a design that is bad at everything.  Between those two designs there is a
gradient that matters enormously and the score cannot see it.  That is the
classic sparse-reward problem, and the classic answer is to reward the
intermediate capability directly until it is reliable, then stop.

Staging also spends the budget where the information is.  A design that cannot
stay upright in water learns nothing from being flown through three domains and
nine transitions; it fails in the first eight seconds and the remaining ninety
percent of the evaluation is measuring the same failure repeatedly.

The stages
----------
``0  single``
    One medium at a time, from a placed start.  Can it operate at all.
``1  directed``
    One medium, but going somewhere: hold depth, hold height, make ground.
``2  crossing``
    One boundary, from a placed start, scored on how the crossing was made.
``3  chain``
    Two media and the crossing between them, continuously, with no reset.
``4  mission``
    The full schedule.

Promotion and demotion
----------------------
A design is evaluated at its own stage and one above, so there is always a
gradient pointing up.  It is promoted when it clears the stage's bar, and it can
be *demoted* -- because the judge's bar ratchets, and a design that was
promoted under a looser bar should not keep a stage it can no longer earn.
Demotion is what stops the curriculum from becoming a set of participation
awards as the standard rises.

The stage is recorded on the design and reported.  "Half the archive is at stage
2 and nothing has reached stage 4" is a sentence about the state of the search
that no scalar score can produce.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: The difficulty ladder.  ``(name, what it asks, the bar to leave it)``.
#:
#: The bars are deliberately modest: this ladder decides *what a design is asked
#: to do next*, not how good it is.  How good it is, is the judge's ladder, and
#: conflating the two would put tuning constants back in the place this project
#: keeps removing them from.
STAGES: list[tuple[str, str, float]] = [
    ("single", "operate in one medium at a time", 0.25),
    ("directed", "hold depth, hold height, make ground", 0.35),
    ("crossing", "cross one boundary and arrive usable", 0.35),
    ("chain", "two media and the crossing between them, continuously", 0.30),
    ("mission", "the full schedule", 0.0),
]
N_STAGES = len(STAGES)

#: The triphibian island's ladder (``Curriculum(weakest=True)``): same five
#: stages, but every one of them reads the *weaker* media instead of the best.
#: On an all-media island ``stage_score`` pays the best medium at stage 0 and the
#: best two at stage 3, so the 75% of selection the curriculum half carries at
#: stage 0 went to whatever one medium was cheapest -- the trap the island exists
#: to get out of.  Order the competences ``c1 >= c2 >= c3``:
#:
#: ``second``   c2, the second-best medium: operate in two media.
#: ``third``    c3, the weakest: operate in all three.
#: ``crossing`` own crossings' ``crossed * quality``, times ``min(1, c3 / bar1)``.
#: ``chain``    ``cbrt(c1 c2 c3) * max(crossed, 0.1)``.
#: ``mission``  ``mission_fraction``, as everywhere.
WEAKEST_STAGE_NAMES: tuple = ("second", "third", "crossing", "chain", "mission")

#: Bars to leave each stage of the triphibian ladder.  Set from arch46's 7,804
#: Tier-1 evaluations (``runs/arch46/events.jsonl``, gens 0-499), never from
#: what the capability ought to look like:
#:
#: * ``second`` 0.055 -- p95 of c2.  c2 is 0 in 77.6% of evaluations; its p90 is
#:   0.020, and a machine with its actuators held still reaches **0.0199**
#:   (gannet, seed 1: air 0.128 gliding, water 0.020;
#:   ``experiments/triphibian_still``), so p90 would promote a still machine.
#:   0.055 is 2.8x that ceiling; 5.1% of evaluations (396) clear it.
#: * ``third`` 0.012 -- p95 of c3 among the 396 that clear the first bar (the
#:   population this stage is asked of).  c3 is nonzero there in 11.1%, median
#:   of the nonzero 0.0115.  A still machine's c3 is 0.0000 in all 14 still
#:   evaluations (7 plans x 2 seeds).
#: * ``crossing``, ``chain``, ``mission`` -- the shared ladder's 0.35, 0.30, 0.0,
#:   because those stages read the same crossing quantities every island's
#:   stages 2-3 read.  Unmeasured for this island: no arch46 evaluation had all
#:   three media above 0.15.
WEAKEST_BARS: tuple = (0.055, 0.012, 0.35, 0.30, 0.0)


def triphibian_stage_score(stage: int, comps, crossing: dict | None = None,
                           mission: float = 0.0, best: float | None = None) -> float:
    """What stage ``stage`` of the triphibian ladder reads.

    ``comps`` is the three competences (a sequence, or a dict by medium; a medium
    with no segment is a zero, not a gap -- a machine that cannot be evaluated in
    a medium cannot operate in it).  ``crossing`` is ``component_means`` over the
    island's own crossings.  See ``WEAKEST_STAGE_NAMES`` for the ladder.
    """
    vals = list(comps.values()) if isinstance(comps, dict) else list(comps)
    vals = sorted((float(max(v, 0.0)) for v in vals), reverse=True)
    vals = (vals + [0.0, 0.0, 0.0])[:3]
    c1, c2, c3 = vals
    tc = crossing or {}
    if stage <= 0:
        return c2
    if stage == 1:
        return c3
    if stage == 2:
        if best is not None:
            return float(best * min(1.0, c3 / WEAKEST_BARS[1]))
        if not tc:
            return 0.0
        quality = float(np.mean([
            tc.get("shock", 0.0), tc.get("control", 0.0),
            tc.get("exit_state", 0.0), tc.get("settle", 0.0),
        ]))
        return float(tc.get("crossed", 0.0) * quality
                     * min(1.0, c3 / WEAKEST_BARS[1]))
    if stage == 3:
        return float(np.cbrt(c1 * c2 * c3) * max(float(tc.get("crossed", 0.0)), 0.1))
    return float(mission)


@dataclass(eq=False)
class StageResult:
    stage: int = 0
    score: float = 0.0
    passed: bool = False
    detail: dict = field(default_factory=dict)


def _own_crossings(transitions, names) -> dict:
    """``component_means`` over the named crossings only.

    Same semantics as ``TransitionSet.component_means`` -- a crossing that was
    tested and failed contributes zero to every component -- restricted to the
    transitions an island owns.  A named crossing that was never tested is
    absent, not zero, exactly as it is there.
    """
    results = getattr(transitions, "results", {}) or {}
    own = [r for k, r in results.items() if k in names]
    if not own:
        return {}
    keys = own[0].components.keys()
    return {k: float(np.mean([r.components[k] for r in own])) for k in keys}


def best_crossing(transitions, names=None) -> float | None:
    """The best single crossing's ``approach * quality``, or None if the
    evaluation carries no per-crossing results.

    Stage 2 asks for *one* boundary ("cross one boundary and arrive usable")
    and read the product of two means over every crossing probed, so one clean
    crossing of four scored 0.25 x 0.25 = 0.0625 against a bar of 0.35 and no
    cell could leave the stage on a single crossing (docs/TIER2_REVIEW.md,
    2026-12-15).  An uncrossed probe has no quality and reads 0.
    """
    results = getattr(transitions, "results", None)
    if not results:
        return None
    own = [r for k, r in results.items() if names is None or k in names]
    if not own:
        return 0.0
    return float(max(
        r.components["crossed"] * float(np.mean([r.components[c] for c in
                                                 ("shock", "control", "exit_state", "settle")]))
        for r in own))


def stage_score(stage: int, result, transitions=None, *,
                domains=None, transition_names=None, weakest: bool = False) -> float:
    """How well a result answers the question *this* stage asks.

    Each stage reads a different projection of the same evaluation, which is
    what makes the ladder a difficulty ladder rather than a weighting.

    ``domains`` and ``transition_names`` restrict every stage to an island's own
    media and crossings.  Without them the stages read all three media, and on a
    specialist island that pays for someone else's.  Measured at arch39's
    generation-180 checkpoint: 96.4% of the air island's elites and 96.4% of the
    land island's were better in another medium than in their own -- 73 of 83
    and 103 of 110 of them in *water* -- with a median own competence of 0.032
    and 0.055; arch38 showed the same (97.1% and 75.9%).  Stage 0 read "the best
    medium anywhere" with the island half at the 0.25 handover floor, so three
    quarters of a specialist island's selection went to whatever medium was
    cheapest.  None means every medium, which is the generalist's own set and
    what a curriculum unpickled from an earlier run keeps.

    ``weakest`` reads the triphibian ladder instead (``triphibian_stage_score``):
    every stage reads the weaker media, and a medium of ``domains`` with no
    segment counts as zero.
    """
    segs = getattr(result, "segments", {}) or {}
    if weakest:
        own = domains if domains is not None else ("air", "water", "land")
        comps = {d: float(getattr(segs[d], "competence", 0.0)) if d in segs else 0.0
                 for d in own}
        tc = {}
        if transitions is not None:
            try:
                tc = (_own_crossings(transitions, transition_names)
                      if transition_names is not None
                      else transitions.component_means())
            except Exception:
                tc = {}
        return triphibian_stage_score(
            stage, comps, tc, float(getattr(result, "mission_fraction", 0.0)),
            best=best_crossing(transitions, transition_names))
    if not segs:
        return 0.0
    if domains is not None:
        segs = {d: s for d, s in segs.items() if d in domains}
        if not segs:
            return 0.0
    comps = {d: float(getattr(s, "competence", 0.0)) for d, s in segs.items()}
    meas = {d: dict(getattr(s, "measurements", {}) or {}) for d, s in segs.items()}
    tc = {}
    if transitions is not None:
        try:
            tc = (_own_crossings(transitions, transition_names)
                  if transition_names is not None
                  else transitions.component_means())
        except Exception:
            tc = {}

    if stage == 0:
        # Can it operate at all, anywhere.  The *best* medium, not the worst:
        # the whole point of this stage is to reward a specialist for being one.
        return max(comps.values(), default=0.0)

    if stage == 1:
        # Going somewhere, in whichever medium it is best at.  Reads the raw
        # ladder measurements rather than competence, because "held depth" and
        # "scored well in water" are not the same claim.
        #
        # Each one is the cruise phase's *progress* along its commanded heading
        # (``TriphibianEnv._task_scores``): speed along the heading over the
        # command, capped at 1, with a soft penalty on speed across it -- the
        # same definition in every medium, so the three are comparable.  A
        # machine standing still scores 0 and one drifting across the heading
        # scores 0; progress may be passive (a glide), which is the user's rule.
        #
        # Until 2026-09-21 this read `station_keeping / 0.17`, `water_headway`
        # and `land_speed / 0.4`; until 2026-09-22 the cruise phase's tracking,
        # which gave a population that could not yet follow commands a median
        # of exactly zero for 102 generations.
        #
        # Air progress counts only while airborne (ROADMAP AE, 2026-09-23): it
        # was read raw, and a body that had fallen into the sea by 3.5 s still
        # read 0.23 at the median -- the launch coasting it along the heading.
        # Air supplied this stage's maximum in 105 of 223 arch42 evaluations.
        best = 0.0
        for dom, key in (("air", "cruise_progress"), ("water", "cruise_progress"),
                         ("land", "walk_progress")):
            v = float(np.clip(meas.get(dom, {}).get(key, 0.0), 0.0, 1.0))
            if dom == "air":
                v *= float(np.clip(meas.get("air", {}).get("airborne_fraction", 0.0), 0.0, 1.0))
            best = max(best, v)
        return best

    if stage == 2:
        # One crossing, made well.  Conditioned on crossing at all so that
        # never attempting it cannot look like doing it cleanly.
        best = best_crossing(transitions, transition_names)
        if best is not None:
            return best
        if not tc:
            return 0.0
        quality = float(np.mean([
            tc.get("shock", 0.0), tc.get("control", 0.0),
            tc.get("exit_state", 0.0), tc.get("settle", 0.0),
        ]))
        return float(tc.get("crossed", 0.0) * quality)

    if stage == 3:
        # Two media plus the crossing, so the weakest of a *pair* rather than of
        # all three.  This is the rung where an amphibian lives and a triphibian
        # does not yet have to.
        vals = sorted(comps.values(), reverse=True)
        if not vals:
            return 0.0
        if len(vals) < 2:
            # A single-medium island has no second medium of its own to chain.
            # Its pair is its own medium with itself -- operate in it, and get in
            # and out of it across the island's own crossings -- rather than a
            # zero that would cap every specialist island at stage 2, or a
            # foreign medium that would reopen the leak this function closes.
            if domains is None:
                return 0.0
            vals = [vals[0], vals[0]]
        pair = float(np.sqrt(vals[0] * vals[1]))
        return pair * max(float(tc.get("crossed", 0.0)), 0.1)

    # stage 4: the mission as scored everywhere else.
    return float(getattr(result, "mission_fraction", 0.0))


#: A raw score at or below this is zero (ROADMAP 2026-10-10 N5).
ZERO_SCORE = 1e-9


def _standing(window, x: float, min_n: int) -> float:
    """``x``'s standing in ``window``: the share strictly below it; 0 at zero."""
    x = float(x)
    if x <= ZERO_SCORE:
        return 0.0
    if len(window) < min_n:
        return 0.5
    return float(np.mean(np.asarray(window, float) < x))


@dataclass(eq=False)
class Curriculum:
    """Tracks what each lineage is ready to be asked.

    Stages are held per *cell* rather than per design, because a design is
    transient and the region of behaviour space it occupies is not.  A cell that
    has produced a stage-3 design should be asking its next occupants stage-3
    questions, even though the individual that earned it has been replaced.
    """

    stages: dict = field(default_factory=dict)
    promotions: int = 0
    demotions: int = 0
    #: The island's own media and crossings; every stage reads only these.
    #: None reads all of them -- the generalist's set, and what a curriculum
    #: pickled before this field existed keeps, so resuming an earlier run does
    #: not change its selection mid-run.  See ``stage_score``.
    domains: tuple | None = None
    transition_names: tuple | None = None
    #: Read the triphibian ladder (``triphibian_stage_score``) with its own bars
    #: (``WEAKEST_BARS``).  A curriculum pickled before this field existed reads
    #: False through ``getattr``, so a resumed island keeps its ladder.
    weakest: bool = False

    #: Recent (island_score, curriculum_score) pairs *per stage*.  Bounded
    #: window: this is a question about the population now, not about the whole
    #: run.
    #:
    #: Keyed by stage because the stages ask different questions and their
    #: answers are not on one scale.  Pooling them, which is what the first
    #: version did, meant a stage-2 design (``crossed * quality``, usually zero)
    #: was ranked inside a window dominated by stage-0 designs (``max
    #: competence``, around 0.6), so it landed in the bottom quantile for having
    #: been promoted.  Measured over arch31's 9384 evaluations: mean fitness by
    #: stage 0.568 / 0.414 / 0.302 / 0.380 and corr(fitness, stage) = -0.35 --
    #: the search docked a design for advancing, and ``Curator.prune`` then
    #: dropped whatever sat below its neighbourhood's 25th percentile.
    _recent: dict = field(default_factory=dict)
    #: Unused.  Kept only so that unpickling a pre-2026-09 state does not fail;
    #: the applied weight has always been ``stage / (N_STAGES - 1)`` and the
    #: telemetry now reports that instead of this field, which nothing writes.
    _handover: float = 0.0
    window: int = 256
    #: Samples a stage's window needs before its quantiles mean anything.
    min_rank_samples: int = 12
    #: Floor under the island half's weight.  At ``stage/4`` alone the weight
    #: was 0 for the 69% of arch31's evaluations that sat at stage 0, so the
    #: island objective -- which for the generalist island *is* the mission --
    #: contributed nothing at all to most of the run.
    handover_floor: float = 0.25

    def stage_of(self, cell) -> int:
        return int(self.stages.get(tuple(cell), 0))

    def bar(self, stage: int) -> float:
        """The bar to leave ``stage`` on this curriculum's ladder."""
        s = int(np.clip(stage, 0, N_STAGES - 1))
        return float(WEAKEST_BARS[s] if getattr(self, "weakest", False)
                     else STAGES[s][2])

    def stage_name(self, stage: int) -> str:
        s = int(np.clip(stage, 0, N_STAGES - 1))
        return (WEAKEST_STAGE_NAMES[s] if getattr(self, "weakest", False)
                else STAGES[s][0])

    def seed_stage(self, cell, stage: int) -> int:
        """Give an unvisited cell the stage its parent had earned.

        Stages are held per cell, and 58.9% of arch31's children landed in a
        cell nobody had occupied -- which started at stage 0 however advanced
        the parent was.  So 69.1% of all evaluations were asked the *easiest*
        question no matter what the lineage had already shown it could do, the
        handover ramp never left its floor, and the mission's share of the
        score stayed at 1.7% for six hundred generations.

        A region is not a lineage, so this is a starting guess and not a grant:
        the cell is still demoted the moment an occupant cannot hold the stage,
        which is what ``update`` already does.
        """
        key = tuple(cell)
        s = self.stage_for(key, stage)
        self.stages[key] = s
        return s

    def stage_for(self, cell, stage: int) -> int:
        """The stage ``seed_stage`` would give ``cell``, without giving it."""
        key = tuple(cell)
        if key in self.stages:
            return int(self.stages[key])
        return int(np.clip(stage, 0, N_STAGES - 1))

    def observe_blend(self, island_score: float, curriculum_score: float,
                      stage: int = 0, mission: float = 0.0,
                      at_floor: bool = False) -> None:
        """Record what each half of the blend said about one design.

        Filed under the stage the design was asked about, because that is the
        only population it is comparable with.  ``at_floor`` marks a design
        competent in none of its island's media (ARCH51_SPEC §D' item 2):
        ``standing`` ranks only against the entries that are not.  A window
        from a checkpoint older than this holds 3-tuples, read as not at the
        floor.
        """
        w = self._recent.setdefault(int(stage), [])
        w.append((float(island_score), float(curriculum_score), float(mission),
                  bool(at_floor)))
        if len(w) > self.window:
            del w[: len(w) - self.window]

    def handover(self, stage: int) -> float:
        """How much weight the island's own objective has earned, in [0, 1].

        The islands are an *early* device.  They exist to grow terrain-adapted
        genes quickly and to stop a dark horse -- good at nothing yet, promising
        -- from being culled before it can show what it is.  Late in a run the
        thing being searched for is a triphibian again, so the island's own
        objective has to take the weight back.

        It used to be a flat 0.5 below stage 4, and that constant was doing real
        damage.  Measured on the 500-generation runs, the air island's champion
        had air competence 0.107 while its stored fitness was 0.5019: the island
        objective, ``competence**1.5``, could contribute at most 0.035, so 96% of
        the selection pressure on the *air* island came from a score that does
        not look at air at all.  Every stage below 4 reads the design's *best*
        medium regardless of island, and since water competence reaches 0.9 where
        air reaches 0.1, the island-blind half rewarded water everywhere.  The
        air island filled with wingless water specialists.

        So the weight is evidence now, in the shape the judge already uses: a
        fixed ladder for what is measured, a population statistic for where the
        line sits, and a ratchet so it only ever moves one way.

        It used to add a second term: weight whichever half was *discriminating*
        more, measured as the ratio of the two p90-p10 spreads.  That rule is
        removed, because measurement showed it does the opposite of its purpose.

        A hard objective has a small spread precisely because nothing can do it
        yet.  `mission_fraction` across arch30's archive spans 0.0437 from p10 to
        p90 while the curriculum score spans 0.5092, so the rule concluded the
        mission "does not discriminate" and handed its weight away -- which
        guarantees the search never learns to do the thing it is for.  Over
        arch30 it averaged 0.197, *below* the 0.25 stage floor it was meant to
        improve on, so it was strictly worse than the ramp it was added to.
        The result was corr(fitness, mission_fraction) = 0.1413 across 653
        elites: 98% of the selection pressure was deciding something other than
        the mission.

        What remains is the stage ramp alone.  It is a scaffold's proper shape:
        the curriculum answers an easier question while a cell cannot answer the
        real one, and hands back as the cell climbs.
        """
        if stage >= N_STAGES - 1:
            return 1.0
        ramp = stage / float(N_STAGES - 1)
        return float(np.clip(max(ramp, self.handover_floor), 0.0, 1.0))

    def standing(self, island_score: float, curriculum_score: float,
                 stage: int = 0, floor_only: bool = True):
        """Both halves of the blend as population quantiles in [0, 1].

        The blend is a convex combination, so it compares the two halves'
        *magnitudes* -- and they are not on the same scale.  Measured over
        arch30: the island half spans 0.0437 from p10 to p90 and the curriculum
        half spans 0.5092, an 11.7x mismatch, so at the weight the ramp actually
        applied (0.2794 mean) the mission contributed 0.0086 against 0.40, about
        2% of the selection variance.  That figure was arrived at two ways --
        from the weights and spreads, and independently as r-squared of the
        measured correlation -- and they agree to 0.001.

        Ranking each half within the recent population removes the mismatch at
        its source: a quantile is on [0, 1] by construction whatever the raw
        scale, so a weight of 0.25 means a quarter of the influence rather than
        a fortieth.

        The window is *per stage*.  A quantile only means anything against
        answers to the same question, and the stages ask different ones -- see
        ``_recent``.  A stage with too few samples to rank returns 0.5 for that
        half rather than a number: "cannot rank this yet" is the honest answer,
        and it neither rewards nor punishes the design for being rare, which is
        what pooling did.

        The cost is honest and worth stating: a quantile is relative to the
        window, so an elite's stored fitness is not comparable across a long run
        the way an absolute score would be.  MAP-Elites compares a challenger
        against the cell's current occupant, and both are scored against
        populations from different times.  The window is long enough that this
        drifts slowly, and the judge already ratchets population quantiles for
        the same reason, but it is a change in what a stored fitness means.

        Since 2026-10-10 (ROADMAP N2) the rank is the share strictly below the
        score and a raw score of zero stands at 0 at any window size: ``<=``
        gave a design at the window's zero mass (0.46-0.99 of it) that mass as
        its standing, so doing nothing scored 0.46-0.99.

        With ``floor_only`` (the default, ARCH51_SPEC §D' item 2) the window is
        only the entries not at the competence floor: with the whole window the
        competent designs sit at 0.9-1.0 and the scalar separates them by 0.1,
        and the quantile should spend its range on the designs that did
        something.  Fewer than ``min_rank_samples`` such entries: a non-zero
        score stands at 0.5, a zero score at 0.
        """
        w = self._ranked_window(stage, floor_only)
        return (_standing([e[0] for e in w], island_score, self.min_rank_samples),
                _standing([e[1] for e in w], curriculum_score, self.min_rank_samples))

    def _ranked_window(self, stage: int, floor_only: bool) -> list:
        """The stage's window, without the entries at the floor if asked."""
        w = self._recent.get(int(stage), [])
        if not floor_only:
            return list(w)
        return [e for e in w if not (len(e) > 3 and e[3])]

    def mission_standing(self, mission: float, stage: int = 0,
                         floor_only: bool = True) -> float:
        """``mission_fraction`` as a population quantile, on the same scale.

        The blend's two halves decide *how well this design answered the
        question its cell was asked*, and measurement says that is not the same
        thing as the mission: over arch31's 9384 evaluations corr(archive
        fitness, mission_fraction) = 0.159, corr with the *weakest* competence --
        which is what ``mission_fraction`` is built on -- was 0.003, and corr
        with the energy margin 0.056.  The scalar that drives replacement,
        parent choice and pruning could not see two of the four factors in its
        own objective.

        Injecting the mission as a third quantile is the smallest change that
        fixes that: it arrives on [0, 1] like the other two, and because
        ``mission_fraction`` is already ``min(comp)^0.5 * mean(comp) *
        energy_fraction * transition_fraction`` it carries the weakest medium,
        the battery and the crossings in the proportions the task itself
        defines, rather than in weights someone typed.

        Ranked like ``standing`` (strictly below, zero stands at 0; ROADMAP N2;
        against the entries not at the floor when ``floor_only``).
        """
        w = self._ranked_window(stage, floor_only)
        return _standing([e[2] for e in w], mission, self.min_rank_samples)

    def evaluate(self, cell, result, transitions=None, *,
                 stage: int | None = None) -> StageResult:
        """Score a design at its cell's stage, and at the next one up.

        ``stage`` overrides the cell's own, for a dry run on a cell not yet
        seeded (see ``stage_for``).
        """
        s = self.stage_of(cell) if stage is None else int(stage)
        own = dict(domains=getattr(self, "domains", None),
                   transition_names=getattr(self, "transition_names", None),
                   weakest=getattr(self, "weakest", False))
        here = stage_score(s, result, transitions, **own)
        nxt = stage_score(min(s + 1, N_STAGES - 1), result, transitions, **own)
        bar = self.bar(s)
        return StageResult(
            stage=s,
            # Always a gradient upward: the next stage's score is visible even
            # to a design that has not been promoted, so there is something to
            # climb toward rather than a cliff at the promotion boundary.
            score=float(here + 0.25 * nxt),
            passed=here >= bar,
            detail={"here": round(here, 4), "next": round(nxt, 4), "bar": bar},
        )

    def update(self, cell, sr: StageResult) -> str:
        """Promote or demote the cell.  Returns what happened.

        Promotion needs two things: passing this stage's bar, and a *nonzero*
        answer to the next stage's question.  The bar alone let a cell climb on
        its best medium and then face-plant on a question it had never touched:
        arch30 logged 764 promotions against 17 demotions while the typical
        cell sat at stage 1 and five cells ever reached "chain" -- swimmers
        passing "directed" on depth-hold, being promoted into "crossing", and
        scoring zero there forever.  Zero is not a tunable: a design that has
        never once crossed a boundary gains nothing from being asked about
        crossings, and one that has -- however badly -- has something for the
        gradient in ``evaluate`` to climb.
        """
        key = tuple(cell)
        s = self.stage_of(key)
        if getattr(self, "weakest", False):
            # The triphibian ladder's stages read quantities on different scales
            # (c2 against 0.055, c3 against 0.012), so comparing stage s's answer
            # with stage s-1's bar -- the shared rule below -- would demote a
            # cell for a c3 under 0.4 x 0.055 = 0.022, above the bar it was
            # promoted on.  Each stage's hold line is 0.4 of its *own* bar
            # instead, and promotion asks that the next answer already clears
            # the next line, so a promoted cell is not demoted on its next visit.
            nxt, here = sr.detail.get("next", 0.0), sr.detail.get("here", 0.0)
            if (sr.passed and s < N_STAGES - 1 and nxt > 0.0
                    and nxt >= 0.4 * self.bar(s + 1)):
                self.stages[key] = s + 1
                self.promotions += 1
                return "promoted"
            if s > 0 and here < 0.4 * self.bar(s):
                self.stages[key] = s - 1
                self.demotions += 1
                return "demoted"
            return "held"
        if sr.passed and s < N_STAGES - 1 and sr.detail.get("next", 0.0) > 0.0:
            self.stages[key] = s + 1
            self.promotions += 1
            return "promoted"
        # Demotion: the judge's bar ratchets, so a stage earned under a looser
        # standard has to be re-earned.  Without this the curriculum turns into
        # a record of what was once true.
        if s > 0 and sr.detail.get("here", 0.0) < 0.4 * STAGES[s - 1][2]:
            self.stages[key] = s - 1
            self.demotions += 1
            return "demoted"
        return "held"

    def rebuild_from(self, archive) -> dict:
        """Re-key the stage record after the descriptor axes have moved.

        ``stages`` is keyed by cell coordinate, and a learned-descriptor refit
        re-files every elite, so after a refit the old keys name regions that no
        longer exist while the surviving elites have coordinates nobody has a
        stage for.  Measured on arch31's generalist island at generation 599:
        **1,040 stage entries against 251 live cells, of which only 100 (9.6%)
        named a cell that still existed, and 60.2% of live cells had no entry at
        all** -- so every one of them was asked the stage-0 question again.
        With twenty-three refits over the run, the curriculum was being reset
        underneath the population on a schedule.

        The stage travels on the elite (``meta["stage"]``), so it can simply be
        re-read from the archive under the new coordinates.  Where two designs
        merge into one cell the higher stage wins: the region has demonstrably
        produced an answer to the harder question, and ``update`` will demote it
        again within a generation if its occupant cannot hold it.
        """
        before = len(self.stages)
        fresh: dict = {}
        for cell, e in archive.cells.items():
            s = int((getattr(e, "meta", None) or {}).get("stage", 0))
            fresh[tuple(cell)] = max(fresh.get(tuple(cell), 0), s)
        self.stages = fresh
        return {"stages_before": before, "stages_after": len(fresh)}

    def forget(self, cell) -> None:
        """Drop a cell's stage when the cell itself is gone.

        Without this the record outlives the design.  A cell that was promoted
        and then quarantined, pruned or invalidated left its stage behind, and
        the summary below reported it forever.
        """
        self.stages.pop(tuple(cell), None)

    def report(self) -> dict:
        if not self.stages:
            return {"stages": {}, "promotions": 0, "demotions": 0,
                    "reached": 0, "typical": 0}
        counts = {}
        for s in self.stages.values():
            counts[self.stage_name(s)] = counts.get(self.stage_name(s), 0) + 1
        vals = sorted(self.stages.values())
        return {
            "stages": counts,
            "promotions": self.promotions,
            "demotions": self.demotions,
            # The furthest any one cell has got, and where the archive actually
            # is.  Reporting only the first overstates progress badly: an
            # archive of twenty cells at "single" and one at "directed" was
            # being summarised as stage 2, because ``max`` was taken over cells
            # that had since been removed as well as those still present.
            "reached": vals[-1],
            "typical": vals[len(vals) // 2],
            # The blend is now a moving quantity, so it has to be in the record
            # or a later reading of a run cannot tell what it was scored on.
            #
            # This used to log ``_handover``, a field nothing ever writes, so
            # every arch31 generation line reported handover 0.0 while the
            # weight actually applied was ``stage/4``.  A telemetry field that
            # reports a constant no code reads is worse than no field.
            "handover_floor": round(self.handover_floor, 4),
            "handover_typical": round(self.handover(vals[len(vals) // 2]), 4),
            "handover_mean": round(
                float(np.mean([self.handover(s) for s in self.stages.values()])), 4),
            "rank_windows": {self.stage_name(s): len(w) for s, w in sorted(self._recent.items())},
        }


# --------------------------------------------------------------------------
# Distance: how far from an interface a crossing starts (ROADMAP Y/O)
# --------------------------------------------------------------------------


@dataclass(eq=False)
class DistanceCurriculum:
    """Move each transition probe's start back as the population crosses it.

    Six runs have scored 0/2 continuous transitions, and a continuous
    evaluation today would zero every leg after the first for almost everyone
    (``probe_continuity``: 0 of 90 completed both, 2026-09-22).  So the probe
    stays, and its start steps back from the interface -- deeper, higher,
    further seaward or up the beach -- whenever ``advance_share`` of the last
    ``window`` evaluations crossed from where it is now.  At its start it is
    today's probe; at ``max_back`` it approaches the continuous mission.  The
    air launch (item O) is the same rule run the other way: it steps down from
    30 m by ``launch_step`` whenever ``advance_share`` of the window's air
    segments reached ``launch_bar`` competence, to ``launch_floor``.

    Every number here is a parameter because none of them has been measured:
    the step rule needs crossing rates by start distance first (ROADMAP item
    10).  Off unless the search enables it.
    """

    kinds: tuple = ("air_to_water", "water_to_air", "water_to_land", "land_to_water")
    step: float = 0.5
    advance_share: float = 0.5
    window: int = 200
    max_back: float = 20.0
    launch_height: float = 30.0
    launch_step: float = 2.0
    launch_floor: float = 4.0
    launch_bar: float = 0.1
    back: dict = field(default_factory=dict)
    _seen: dict = field(default_factory=dict)

    def observe(self, result) -> None:
        """Record one Tier-1 result's crossings and its air score."""
        for kind, tr in (getattr(getattr(result, "transitions", None), "results", {}) or {}).items():
            if kind in self.kinds and abs(float(getattr(tr, "start_back", 0.0))
                                          - self.back.get(kind, 0.0)) < 1e-9:
                self._push(kind, bool(tr.crossed))
        air = (getattr(result, "segments", {}) or {}).get("air")
        if air is not None:
            self._push("air_launch", float(air.competence) >= self.launch_bar)

    def _push(self, key: str, ok: bool) -> None:
        w = self._seen.setdefault(key, [])
        w.append(ok)
        if len(w) > self.window:
            del w[: len(w) - self.window]

    def update(self) -> list:
        """Step any start the population has earned.  Returns the moves."""
        moves = []
        for key, w in list(self._seen.items()):
            if len(w) < self.window or sum(w) < self.advance_share * len(w):
                continue
            if key == "air_launch":
                new = max(self.launch_height - self.launch_step, self.launch_floor)
                if new < self.launch_height:
                    moves.append({"what": key, "from": self.launch_height, "to": new,
                                  "share": round(sum(w) / len(w), 3)})
                    self.launch_height = new
            else:
                old = self.back.get(key, 0.0)
                new = min(old + self.step, self.max_back)
                if new > old:
                    moves.append({"what": key, "from": old, "to": new,
                                  "share": round(sum(w) / len(w), 3)})
                    self.back[key] = new
            # Evidence gathered at the old distance says nothing about the new.
            self._seen[key] = []
        return moves

    def apply(self, spec) -> None:
        """Write the current starts into the mission spec the evaluators read."""
        spec.transition_back = {k: float(v) for k, v in self.back.items() if v > 0.0}
        spec.air_launch_height = (None if self.launch_height >= 30.0
                                  else float(self.launch_height))

    def report(self) -> dict:
        return {"back": {k: round(v, 3) for k, v in sorted(self.back.items())},
                "launch_height": round(self.launch_height, 3),
                "window_share": {k: (round(sum(w) / len(w), 3) if w else None)
                                 for k, w in sorted(self._seen.items())}}
