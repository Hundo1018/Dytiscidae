"""Tier 1 and Tier 2 evaluation, and the scoring that turns them into fitness.

Tier 1 measures short episodes and *extrapolates* the forty-five minute mission
from steady-state power.  That is legitimate for the cruise phases -- steady
cruise is steady, and measuring 12 s of it tells you what 300 s of it costs --
but it is exactly the kind of shortcut that a search will learn to exploit.  So
the extrapolation is guarded:

  * a candidate that has not reached steady state within the window is scored on
    its worst window, not its mean;
  * transitions are simulated rather than extrapolated, because they are
    transient by definition and are where the energy and the structure go;
  * Tier 2 re-runs promoted elites on the real schedule, and any elite whose
    Tier-1 estimate was optimistic by more than a set fraction is flagged to the
    curator as an extrapolation exploit.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from ..control.cpg import TWIST_DIM, CPGParams, MobilityBasis, Policy
from ..core.phenotype import Phenotype
from ..physics.energy import transition_energy
from .tasks import PAIRED_MEDIA, pair_of, schedule_for, task_seed
from .transitions import TransitionSet, run_transition
from .triphibian import (
    DOMAIN_CYCLE,
    Domain,
    MissionResult,
    MissionSpec,
    SegmentResult,
    TriphibianEnv,
    evaluate_tier0,
    pair_partner_of,
)


@dataclass(eq=False)
class Controller:
    """Everything needed to drive one machine: rhythm, axes, and intent."""

    params: CPGParams
    policy: Policy | None = None
    bases: dict[str, MobilityBasis] | None = None

    def basis_for(self, domain: Domain) -> MobilityBasis | None:
        if not self.bases:
            return None
        # Land uses the air basis: contact-dominated motion is not well captured
        # by a fluid-probe identification, and the air basis at least describes
        # the machine's own limb coordination.
        key = "water" if domain is Domain.WATER else "air"
        return self.bases.get(key)


@dataclass(eq=False)
class SummedPolicy:
    """The per-candidate policy plus the shared one, as a single policy.

    The batched evaluator sums the two intents at the point of use.  The
    single-machine paths -- Tier-2 verification, the continuous mission, the
    showcase -- take one policy object, so before this they could only run the
    per-candidate half, and verified a design under a control law that was not
    the one its Tier-1 score was earned with.  The critic reads exactly that
    gap and would have charged the difference to the design.

    The shared half is evaluated at its mean.  These paths bank no trajectory,
    so there is nothing for exploration noise to be for, and a verification
    pass is the last place a stored number should carry any.
    """

    own: object = None
    shared: object = None
    n_modes: int = 6
    #: The basis this controller is driving.  Needed because the shared half
    #: commands a body twist and only the basis knows how to deliver one.
    basis: object = None

    def act(self, obs) -> np.ndarray:
        # Mode coefficients, then -- when either half has the gain channel --
        # the summed gain intent after them (``split_command`` reads it).
        c = np.zeros(self.n_modes)
        gain, has_gain = 0.0, False
        if self.own is not None:
            a = np.asarray(self.own.act(obs), float)
            c[: min(len(a), self.n_modes)] += a[: self.n_modes]
            if len(a) > self.n_modes:
                gain, has_gain = gain + float(a[self.n_modes]), True
        if self.shared is not None:
            a, _logp, _v = self.shared.act(obs, deterministic=True)
            a = np.asarray(a, float)
            if len(a) > TWIST_DIM:
                gain, has_gain = gain + float(a[TWIST_DIM]), True
                a = a[:TWIST_DIM]
            if self.basis is not None:
                a = np.asarray(self.basis.coeffs_for_twist(a), float)
            else:
                # No basis to invert through: the shared half cannot be
                # honoured in mode coordinates, and adding it raw would mean
                # something different on every body.  Dropping it is the
                # conservative reading.
                a = np.zeros(0)
            c[: min(len(a), self.n_modes)] += a[: self.n_modes]
        return np.append(c, gain) if has_gain else c


@dataclass(eq=False)
class SharedController(Controller):
    """A controller carrying a `SummedPolicy`, kept pointed at the right basis.

    The shared half commands a twist, and only a basis can turn a twist into
    coefficients -- but the basis is per medium and `act(obs)` is not told which
    medium it is in.  ``basis_for`` is: it is the one place the domain is known,
    and every single-machine path calls it immediately before the rollout that
    uses its result, so it is the natural place to bind.
    """

    def basis_for(self, domain: Domain) -> MobilityBasis | None:
        basis = super().basis_for(domain)
        if isinstance(self.policy, SummedPolicy):
            self.policy.basis = basis
        return basis


# --------------------------------------------------------------------------
# Transitions
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Tier 1
# --------------------------------------------------------------------------


#: Apex gain, in metres, at which take-off contributes in full.  Set from the
#: measured population rather than from what a take-off ought to look like: over
#: 64 arch34 elites, 7.8% exceed this and the best reaches 1.04 m.
TAKEOFF_FULL = 0.30

#: What a design that never leaves the ground keeps.  Not zero: 78% of arch34's
#: elites are there, and zeroing them would erase the ordering the other terms
#: still carry within that group.
TAKEOFF_FLOOR = 0.05


def step_mark(env) -> tuple:
    """Where an env's step counters stand, for `record_steps`."""
    return (env.steps_run, env.rig_steps)


def record_steps(r: MissionResult, part: str, mark: tuple, env) -> None:
    """Add the steps ``env`` took since ``mark`` to ``r.steps[part]``.

    Steps on `level_margin`'s rig go to ``r.steps["rig"]`` whichever part they
    happened in.  Shared by both evaluators for the reason `finalise_tier1` is.
    """
    rig = env.rig_steps - mark[1]
    r.steps[part] = r.steps.get(part, 0) + env.steps_run - mark[0] - rig
    if rig:
        r.steps["rig"] = r.steps.get("rig", 0) + rig


def finalise_tier1(r: MissionResult, clamped_any: bool) -> None:
    """Turn measured segments and transitions into mission_fraction, and flag
    exploits.

    Extracted so the batched evaluator in ``envs/batchroll.py`` shares it rather
    than carrying a second copy.  Two copies of a scoring rule is how the copies
    stop agreeing.
    """
    competences = [s.competence for s in r.segments.values()]
    energy_fraction = float(
        np.clip(r.energy_available_wh / max(r.energy_required_wh, 1e-6), 0.0, 1.0)
    )
    # Graded, not binary.  A crossing used to contribute 1 or 0 depending only
    # on whether the depth changed sign, so a tumbling arrival at twice the
    # hull's survivable speed counted the same as a clean one.  The quality
    # terms are conditioned on having crossed at all, so refusing the hard
    # crossing cannot raise the average.
    tc = r.transitions.component_means()
    transition_fraction = float(
        tc["crossed"] * (
            0.40
            + 0.60 * float(np.mean([
                tc["shock"], tc["control"], tc["settle"], tc["economy"],
                tc["exit_state"],
            ]))
        )
    )
    # The mission is only as good as its weakest domain: a machine that flies
    # beautifully and cannot dive has completed none of the cycles, so this is a
    # geometric-style aggregate rather than a mean.
    # Take-off enters as a factor with a floor, the same shape the transition
    # term uses, and deliberately not as a fourth competence: `min(competences)`
    # would multiply the whole population by its own zero and delete every
    # gradient the other three domains carry.
    #
    # The floor keeps today's ordering intact -- 78% of arch34's elites gain no
    # height at all and land on it together -- while making the capability the
    # mission is actually blocked on worth twenty times its absence.  Nothing
    # completes a cycle without leaving the ground, so a mission fraction that
    # ignored take-off was scoring a mission nobody could fly.
    #
    # `mission_fraction` is therefore not comparable across this boundary. That
    # is a deliberate trade: arch34's continuous missions ran 0/2 transitions
    # and 0% on-task in air and water, so what is being given up is comparison
    # with a number no design was succeeding at.
    seg_land = r.segments.get(Domain.LAND)
    takeoff_height = float((seg_land.measurements.get("takeoff_height", 0.0)
                            if seg_land is not None else 0.0) or 0.0)
    takeoff_fraction = float(np.clip(takeoff_height / TAKEOFF_FULL, 0.0, 1.0))
    r.mission_fraction = float(
        min(competences) ** 0.5
        * float(np.mean(competences))
        * energy_fraction
        * max(transition_fraction, 0.05)
        * max(takeoff_fraction, TAKEOFF_FLOOR)
    )

    # Exploit detection.
    #
    # The force limiter engaging is not by itself evidence of cheating: an
    # uncontrolled machine tumbling out of the sky trips it too, and that is
    # simply a design that fails.  What makes it an exploit is scoring *well*
    # while outside the model's valid envelope -- that is a candidate whose
    # performance depends on extrapolated coefficients.  So the flag is
    # conditioned on the score, and mere clamping is a proportional penalty.
    if clamped_any:
        if r.mission_fraction > 0.35:
            r.exploit = "scored well while outside the fluid model's valid envelope"
        else:
            r.mission_fraction *= 0.7
            r.notes.append("force limiter engaged (penalised, not disqualified)")
    if any(s.max_actuator_overload > 3.0 for s in r.segments.values()):
        r.exploit = "actuators run far past their thermal rating"

    r.diverged_rollouts = (
        sum(1 for s in r.segments.values()
            if s.failure in ("diverged", "unstable"))
        + sum(1 for t in r.transitions.results.values()
              if t.failure in ("diverged", "unstable"))
    )
    r.n_rollouts = len(r.segments) + len(r.transitions.results)



def _scatter_seed(seed: int, dom) -> int:
    """The initial-condition draw for one domain, derived from the run seed.

    Duplicated arithmetic is how two evaluation paths come to disagree, so this
    is the one definition and `batchroll` imports it rather than repeating it.
    """
    from .triphibian import DOMAIN_CYCLE as _CYCLE
    return (int(seed) * 6364136223846793005
            + 0x9E3779B9 * (_CYCLE.index(dom) + 1)) & 0x7FFFFFFF


def run_segment(env: TriphibianEnv, dom: Domain, seconds: float, ctrl, *,
                scatter_seed: int | None = None, task=None,
                on_step=None) -> SegmentResult:
    """One scored segment: reset, scatter, task, rollout -- a pair in water and land.

    Water and land are run twice from the same initial state, at the task's
    heading and at its opposite (``tasks.antipode``), and the second half is
    scored with the first as its ``pair_partner``.  The environment's own
    random stream is rewound between the halves, so ``reset`` places the
    machine identically and the stream leaves the pair exactly where a single
    segment would have left it.  A first half that fails (diverged, fell
    apart) is the result: there is nothing to pair it with.

    ``task`` is the schedule to run (``None``: the default for ``dom``).  The
    one place a Tier-1 segment, Tier-1.5's leg and Tier-2's legs are run, so
    the three cannot disagree about what a segment is; ``batchroll`` runs the
    same sequence for a batch.
    """
    task = task if task is not None else (
        schedule_for(dom) if dom.value in PAIRED_MEDIA else None)
    state = env.rng.bit_generator.state

    def half(t, partner):
        env.reset(dom)
        if scatter_seed is not None:
            env.scatter(np.random.default_rng(scatter_seed), pose=ctrl.params)
        env.task = t
        env.pair_partner = partner
        try:
            return env.rollout(seconds, params=ctrl.params, policy=ctrl.policy,
                               basis=ctrl.basis_for(dom), domain=dom, on_step=on_step)
        finally:
            env.pair_partner = None

    first = half(task, None)
    if dom.value not in PAIRED_MEDIA or not first.survived:
        return first
    after = env.rng.bit_generator.state
    env.rng.bit_generator.state = state
    second = half(pair_of(task), pair_partner_of(first))
    env.rng.bit_generator.state = after
    return second


def evaluate_tier1(
    p: Phenotype,
    *,
    spec: MissionSpec | None = None,
    controller: Controller | None = None,
    segment_seconds: float = 10.0,
    identify_axes: bool = False,
    seed: int = 0,
    sea_state=None,
    perturb: dict | None = None,
    n_modes: int = 6,
    detail: bool = False,
    on_step=None,
) -> MissionResult:
    """Short dynamic episodes in each domain, plus transitions.

    ``perturb`` scales the fluid model's own coefficients.  The auditor uses it
    to ask whether a design's score depends on those coefficients being exactly
    right; a real machine degrades, an exploit collapses.
    """
    spec = spec or MissionSpec()
    t0 = time.time()

    tier0 = evaluate_tier0(p, spec)
    r = MissionResult(tier=1)
    r.structural_margin = tier0.structural_margin
    r.feasible = tier0.feasible
    r.air_gates = list(tier0.air_gates)
    if not p.segments:
        r.notes.append("empty phenotype")
        r.wall_time = time.time() - t0
        return r

    try:
        # ``detail`` draws the lifting surfaces for a camera: massless,
        # collisionless strips beside the box that collides, so the physics is
        # the same -- which `test_a_film_is_the_evaluation` asserts rather than
        # assumes.
        env = TriphibianEnv(p, seed=seed, sea_state=sea_state, perturb=perturb,
                            detail=detail)
    except Exception as exc:  # a genome that will not compile is simply dead
        r.notes.append(f"compile failed: {type(exc).__name__}: {exc}")
        r.wall_time = time.time() - t0
        return r
    env.air_launch_height = spec.air_launch_height

    ctrl = controller or Controller(params=env.cpg.base)
    if ctrl.params is None:  # see batchroll: the rhythm belongs to the body
        ctrl.params = env.cpg.base

    if identify_axes:
        mark = step_mark(env)
        for dom in (Domain.AIR, Domain.WATER):
            try:
                r.mobility[dom.value] = env.identify(
                    dom, seed=seed, max_modes=n_modes)
            except Exception as exc:
                r.notes.append(f"mobility id failed in {dom.value}: {exc}")
        record_steps(r, "identify", mark, env)
        # Overwrite: a basis belongs to the body it was measured on, and an
        # inherited controller carries its parent's.  See batchroll for the
        # same correction on the batched path.
        ctrl.bases = r.mobility

    # The seed this score was produced under, carried on the result so the
    # archive can record it.  Without it a stored elite's numbers cannot be
    # reproduced: `scatter` draws the initial condition from it, and arch38's
    # archived `takeoff_height` of 2.288 m re-measured as 0.000 for exactly that
    # reason -- the design was preserved and the experiment was not.
    r.eval_seed = int(seed)

    clamped_any = False
    mark = step_mark(env)
    for dom in DOMAIN_CYCLE:
        # The same initial-condition pipeline the batched evaluator uses, with
        # the same seed derivation, because a score and a verification of that
        # score have to begin from the same state.
        #
        # `evaluate_tier1_batch` scatters after every reset and this did not, so
        # the single-machine path -- Tier-2 verification, every probe, and the
        # showcase's own re-measurement -- ran a different experiment from the
        # one whose number it was checking.  Measured over arch38's eight
        # highest-mission elites, median `land_speed` was 0.470 m/s through the
        # batched path and 0.008 m/s through this one: a factor of sixty, on the
        # same body with the same controller.
        # What the segment asks is drawn from the same seed the batched path
        # uses -- see `batchroll.evaluate_tier1_batch`.
        sseed = _scatter_seed(seed, dom)
        seg = run_segment(
            env, dom, segment_seconds, ctrl, scatter_seed=sseed,
            task=schedule_for(dom, np.random.default_rng(task_seed(sseed))),
            on_step=(None if on_step is None
                     else (lambda e, i, _d=dom: on_step(_d, e, i))),
        )
        clamped_any |= env.solver.diag.clamped
        r.segments[dom.value] = seg

    # `land_to_air` was excluded because "nothing gets off the ground"
    # (transitions.py records exactly that for all six seed plans).  Two
    # runs of take-off scoring later, 4.0% of arch36 cleared 0.30 m with a
    # lifting surface while holding posture, so the reason is spent.
    record_steps(r, "segments", mark, env)
    mark = step_mark(env)
    for kind in ("air_to_water", "water_to_air", "water_to_land",
                 "land_to_air"):
        tr = run_transition(env, kind, ctrl,
                            back=float((spec.transition_back or {}).get(kind, 0.0)))
        r.transitions.results[kind] = tr
        r.transition_ok[kind] = tr.crossed
        if tr.failure:
            r.notes.append(f"{kind}: {tr.failure}")
    record_steps(r, "transitions", mark, env)

    # Energy: measured steady power extrapolated over the domain durations, plus
    # simulated transition costs.
    cruise_j = sum(
        s.mean_power * spec.seconds_per_domain * spec.cycles for s in r.segments.values()
    )
    trans_j = sum(transition_energy(p.mass, k) for k in spec.transitions)
    r.energy_required_wh = (cruise_j + trans_j) / 3600.0
    r.energy_available_wh = p.genome.battery_wh * 0.85

    finalise_tier1(r, clamped_any)
    r.wall_time = time.time() - t0
    return r


# --------------------------------------------------------------------------
# Tier 1.5
# --------------------------------------------------------------------------


#: The competence below which a Tier-2 leg counts as failed and the mission
#: stops.  Also the bar a medium must clear for Tier-1.5 to have anything to
#: measure the retention *of* -- one number for "can do this medium at all".
LEG_COMPETENCE_BAR = 0.15


def weakest_domain(competences: dict, floor: float | None = None) -> Domain:
    """The domain a design is worst at, which is the one the mission turns on.

    ``mission_fraction`` is ``min(competence)**0.5 * mean(competence) * ...``,
    so the minimum is the binding term twice over.  If a cheap score is going to
    fail to survive a long leg anywhere, this is where.

    ``floor``: when given, the weakest among the domains *above* it, falling
    back to the weakest overall when none is.  A long leg in a medium the design scored 0 in
    cheaply measures a retention of 0/0 -- arch45, 124 of 147 promotions.
    """
    def pick(cands):
        best = None
        for dom in cands:
            v = float(competences.get(dom.value, 0.0) or 0.0)
            if best is None or v < best[1]:
                best = (dom, v)
        return best[0] if best else None

    above = [] if floor is None else [
        d for d in DOMAIN_CYCLE if float(competences.get(d.value, 0.0) or 0.0) > floor]
    return pick(above) or pick(DOMAIN_CYCLE) or Domain.AIR


def evaluate_tier1_5(
    p: Phenotype,
    *,
    spec: MissionSpec | None = None,
    controller: Controller | None = None,
    seconds: float = 60.0,
    seed: int = 0,
    domain: Domain | None = None,
    competences: dict | None = None,
    sea_state=None,
) -> SegmentResult:
    """One long leg, run only on designs the search has decided to promote.

    A Tier-1 segment is 8 s against a 300 s mission leg -- 2.7% of it -- so
    nothing that *accumulates* is visible to selection at all: a battery that
    drains, a controller that drifts, an attitude that diverges slowly, silt on
    a hull.  Measured over 180 promotions in arch33, the correlation between the
    cheap mission fraction and the verified one was +0.077, which is to say the
    search's own score carries almost no information about the thing it is
    selecting for.

    Sixty seconds is 7.5 Tier-1 segments and a fifth of a mission leg, long
    enough for a drift to show and short enough that the cost scales with
    promotions rather than with population: at most three promotions per
    verification round against a batch of sixteen candidates per generation.

    One leg, not three, and it is the weakest one the design can do at all --
    see ``weakest_domain`` and ``LEG_COMPETENCE_BAR``.

    Returns the scored segment.  Comparing its competence against the Tier-1
    competence for the same domain is the retention number this exists to make
    measurable.
    """
    spec = spec or MissionSpec()
    if not p.segments:
        return SegmentResult(domain=Domain.AIR, duration=seconds,
                             survived=False, failure="empty phenotype")
    dom = domain or weakest_domain(competences or {}, floor=LEG_COMPETENCE_BAR)
    try:
        env = TriphibianEnv(p, seed=seed, sea_state=sea_state)
    except Exception as exc:
        return SegmentResult(domain=dom, duration=seconds, survived=False,
                             failure=f"compile failed: {type(exc).__name__}: {exc}")
    ctrl = controller or Controller(params=env.cpg.base)
    if ctrl.params is None:  # the rhythm belongs to the body
        ctrl.params = env.cpg.base
    return run_segment(env, dom, seconds, ctrl)


# --------------------------------------------------------------------------
# Tier 2
# --------------------------------------------------------------------------


def evaluate_tier2(
    p: Phenotype,
    *,
    spec: MissionSpec | None = None,
    controller: Controller | None = None,
    seed: int = 0,
    time_compression: float = 12.0,
    sea_state=None,
    tier1: MissionResult | None = None,
    label_all_media: bool = False,
) -> MissionResult:
    """The real mission schedule, with disturbances and a random start domain.

    ``time_compression`` shortens each domain leg by a constant factor so a
    forty-five minute mission costs tens of seconds rather than tens of minutes.
    The *energy* accounting is still done over the full duration -- power is
    measured, then charged for the real 300 s -- so compression costs realism in
    the slow dynamics (thermal drift, wave beat frequencies) but not in the
    budget.  Setting it to 1.0 runs the mission honestly, and the orchestrator
    does exactly that for final candidates.

    ``label_all_media``: after the mission, run one leg in each medium it never
    reached (it stops at the first failed leg) and keep them in
    ``probe_segments``, never in ``segments``.  They change nothing the mission
    reports -- not its fraction, its energy, or anything ``fitness`` reads -- and
    exist so the critic gets a label per medium: arch45 failed the first leg in
    143 of 147 promotions, so most Tier-2 results measured one medium.
    """
    spec = spec or MissionSpec()
    t0 = time.time()
    rng = np.random.default_rng(seed)

    r = MissionResult(tier=2)
    r.structural_margin = p.report.min_margin
    r.feasible = p.report.ok
    if not p.segments:
        r.notes.append("empty phenotype")
        return r

    from ..physics.medium import SeaState

    sea = sea_state or SeaState(amplitude=float(rng.uniform(0.0, 0.25)),
                                period=float(rng.uniform(1.6, 3.2)))
    try:
        env = TriphibianEnv(
            p, seed=seed, sea_state=sea,
            current=rng.normal(0, 0.15, 3) * np.array([1, 1, 0.2]),
            wind=rng.normal(0, 1.2, 3) * np.array([1, 1, 0.3]),
        )
    except Exception as exc:
        r.notes.append(f"compile failed: {exc}")
        return r

    ctrl = controller or Controller(params=env.cpg.base)
    if ctrl.params is None:  # see batchroll: the rhythm belongs to the body
        ctrl.params = env.cpg.base

    # Random starting domain, then cycle -- as specified.
    start = int(rng.integers(len(DOMAIN_CYCLE)))
    order = [DOMAIN_CYCLE[(start + i) % len(DOMAIN_CYCLE)]
             for i in range(len(DOMAIN_CYCLE) * spec.cycles)]

    leg_seconds = spec.seconds_per_domain / max(time_compression, 1.0)
    totals: dict[str, list[SegmentResult]] = {}
    completed = 0
    energy_j = 0.0

    def measured_segment(dom, *, probe):
        task = schedule_for(dom, rng)
        env.verification_halves = []
        jit0, numpy0 = env.solver.jit_steps, env.solver.numpy_steps
        mark = step_mark(env)
        start_time = time.perf_counter()
        seg = run_segment(env, dom, leg_seconds, ctrl, task=task)
        wall = time.perf_counter() - start_time
        record_steps(r, "probes" if probe else "segments", mark, env)
        r.verification_legs.append(dict(
            domain=dom.value, probe=probe, seconds_per_half=leg_seconds,
            steps_including_rig=int(env.steps_run - mark[0]),
            compiled_steps=env.solver.jit_steps - jit0, numpy_steps=env.solver.numpy_steps - numpy0,
            wave_amplitude=float(sea.amplitude), halves=env.verification_halves,
            wall_s=round(wall, 6), survived=bool(seg.survived),
            failure=seg.failure, competence=float(seg.competence),
            mean_power_w=float(seg.mean_power),
        ))
        return seg

    for leg_i, dom in enumerate(order):
        # Re-place the machine for the new domain: a real transition was scored
        # separately in Tier 1, and repeating all nine of them here would spend
        # the whole budget on transitions.  The task is drawn, as Tier-1's is:
        # a verifier fixed at one heading (it was pi/2) has the defect it is
        # meant to catch -- a design that only goes one way passes or fails it
        # by where that way points (docs/PAPERS_2610.md §3).
        seg = measured_segment(dom, probe=False)
        totals.setdefault(dom.value, []).append(seg)
        # Charge energy for the *real* leg duration, not the compressed one.
        energy_j += seg.mean_power * spec.seconds_per_domain
        r.verification_legs[-1].update(
            cumulative_wh=energy_j / 3600.0, usable_wh=p.genome.battery_wh * 0.85,
            counted=False)
        if seg.competence < LEG_COMPETENCE_BAR or not seg.survived:
            r.notes.append(f"leg {leg_i} ({dom.value}) failed: {seg.failure or 'incompetent'}")
            break
        completed += 1
        r.verification_legs[-1]['counted'] = True
        if energy_j / 3600.0 > p.genome.battery_wh * 0.85:
            r.notes.append(f"battery exhausted after {completed} of {len(order)} legs")
            break

    for k, segs in totals.items():
        best = max(segs, key=lambda s: s.competence)
        merged = SegmentResult(
            domain=best.domain,
            duration=sum(s.duration for s in segs),
            distance=sum(s.distance for s in segs),
            mean_speed=float(np.mean([s.mean_speed for s in segs])),
            mean_power=float(np.mean([s.mean_power for s in segs])),
            survived=all(s.survived for s in segs),
            competence=float(np.mean([s.competence for s in segs])),
            max_depth=max(s.max_depth for s in segs),
            peak_slam=max(s.peak_slam for s in segs),
            max_actuator_overload=max(s.max_actuator_overload for s in segs),
            # The best leg's own measurements, so a reader can see what that
            # leg was asked (its commanded heading) and what it measured.
            measurements=dict(best.measurements or {}),
        )
        r.segments[k] = merged

    if label_all_media:
        for dom in DOMAIN_CYCLE:
            if dom.value in r.segments:
                continue
            r.probe_segments[dom.value] = measured_segment(dom, probe=True)

    r.energy_required_wh = energy_j / 3600.0 + sum(
        transition_energy(p.mass, kind) for kind in spec.transitions
    ) / 3600.0
    r.energy_available_wh = p.genome.battery_wh * 0.85
    r.mission_fraction = completed / max(len(order), 1)

    # Cross-check the Tier-1 extrapolation.  A large optimistic gap means the
    # short window was not representative, which is a search exploit rather than
    # a modelling detail, so the curator needs to hear about it.
    if tier1 is not None and tier1.mission_fraction > 0.05:
        ratio = r.mission_fraction / tier1.mission_fraction
        if ratio < 0.45:
            r.exploit = (
                f"tier-1 overestimated by {1/max(ratio,1e-3):.1f}x "
                "(short window was not steady state)"
            )
        r.notes.append(f"tier1->tier2 retention {ratio:.2f}")

    r.wall_time = time.time() - t0
    return r


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

#: Behaviour descriptor axes for the MAP-Elites archive.
#:
#: Chosen so the resulting map answers the question the user actually asked --
#: "what specification is achievable?" -- rather than merely "what is best".
#: Mass and density ratio span the *design* question (how big, how buoyant);
#: the two competences span the *capability* question (does it fly, does it
#: dive).  Land competence is deliberately in the fitness rather than an axis,
#: because walking is the easiest of the three and would waste a dimension.
BD_AXES = [
    ("log_mass", math.log10(0.4), math.log10(40.0), 10),
    ("density_ratio", 0.15, 1.5, 8),
    ("air_competence", 0.0, 1.0, 8),
    ("water_competence", 0.0, 1.0, 8),
]


def behaviour_descriptor(p: Phenotype, r: MissionResult) -> np.ndarray:
    air = r.segments.get("air")
    water = r.segments.get("water")
    return np.array(
        [
            math.log10(max(p.mass, 1e-3)),
            p.density_ratio,
            air.competence if air else 0.0,
            water.competence if water else 0.0,
        ]
    )


#: The objectives a design is judged on, all "higher is better".
#:
#: These are kept *separate* rather than summed because summing them means
#: choosing an exchange rate between them, and I have no basis for choosing one.
#: The 0.10 coefficients in ``fitness`` below say that a tenth of the structural
#: margin is worth a tenth of the energy margin is worth a tenth of the land
#: competence.  That is not an engineering judgement, it is three numbers I
#: typed, and the cost of typing them is invisible: a design that is worse on
#: the weighted sum but better on an axis the weights undervalue is silently
#: discarded, and nothing in the run ever reports that it happened.
OBJECTIVE_NAMES = ("mission", "structure", "energy")


def objectives(p: Phenotype, r: MissionResult) -> np.ndarray:
    """The objective vector used to decide who occupies a cell.

    Feasibility is not an objective, it is a gate: an infeasible design gets a
    sentinel first component so it can never dominate a feasible one, however
    good its other numbers look.
    """
    if r.exploit:
        return np.array([-1.0, -1.0, -1.0])
    mission = r.mission_fraction if r.feasible else -0.5 + 0.5 * r.mission_fraction
    return np.array([
        float(mission),
        float(np.clip(r.structural_margin, -1.0, 3.0)),
        float(np.clip(r.energy_margin, -1.0, 2.0)),
    ])


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """True when ``a`` is at least as good everywhere and better somewhere."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.all(a >= b - 1e-12) and np.any(a > b + 1e-12))


def fitness(p: Phenotype, r: MissionResult, spec: MissionSpec | None = None) -> float:
    """Scalar quality within a behaviour cell.

    Mission completion dominates.  Everything else is a tie-breaker that keeps
    the elite in a cell from being a fragile one-off: structural margin, energy
    margin, and land competence all push toward designs that would still work if
    the numbers moved a little.
    """
    spec = spec or MissionSpec()
    if r.exploit:
        return 0.0

    base = r.mission_fraction
    land = r.segments.get("land")
    land_c = land.competence if land else 0.0

    margin = float(np.clip(r.structural_margin, -1.0, 3.0))
    margin_term = 0.10 * float(np.clip(margin / 2.0, 0.0, 1.0))
    energy_term = 0.10 * float(np.clip(r.energy_margin, 0.0, 2.0) / 2.0)
    land_term = 0.10 * land_c

    if not r.feasible:
        # Infeasible designs are not zeroed -- that would flatten the landscape
        # and remove the gradient back toward feasibility -- but they can never
        # outrank a feasible one.
        return 0.25 * float(np.clip(1.0 + margin, 0.0, 1.0)) * (0.2 + 0.8 * base)

    return float(np.clip(base + margin_term + energy_term + land_term, 0.0, 2.0))
