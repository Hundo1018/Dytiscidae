"""The co-evolution loop: morphology and control, curated.

One generation is:

    1. the curator classifies the run and sets search pressure
    2. it selects a parent from the archive, weighting fitness, curiosity,
       frontier position and recency
    3. it selects mutation operators by bandit
    4. the child is built, gated at Tier 0, and evaluated at Tier 1
    5. the child's controller is inherited and locally refined
    6. the outcome is credited back to the operators and the parent
    7. elites are promoted to Tier 2 within budget, exploits are quarantined,
       and crowded regions are thinned

Morphology and control co-evolve rather than being optimised in sequence,
because they are not separable: the mobility basis a controller commands is a
property of the *body*, so a controller is only meaningful relative to the
morphology it was measured on.  Inheriting the parent's controller and refining
it is what makes that affordable -- a child body is usually similar enough to
its parent that the parent's policy is a good starting point, and re-identifying
the axes from scratch every time would cost more than the evaluation.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..control.cpg import TWIST_DIM, CPGParams, MobilityBasis, Policy
from ..core.genome import Genome, crossover, mutate, random_genome
from ..core.phenotype import build
from ..core.bodyplans import seed_population
from ..envs.evaluate import (
    BD_AXES,
    OBJECTIVE_NAMES,
    Controller,
    behaviour_descriptor,
    evaluate_tier1,
    evaluate_tier1_5,
    evaluate_tier2,
    fitness,
    objectives,
)
from ..envs.triphibian import MissionSpec, TriphibianEnv, evaluate_tier0
from ..ops.telemetry import Telemetry
from ..envs.transitions import TransitionSet
from .archive import Archive
from .auditor import Auditor
from .critic import CRITIC_TARGETS, Critic, critic_features, expensive_outcome
from .curator import Curator
from .curriculum import STAGES, WEAKEST_BARS, ZERO_SCORE, Curriculum
from .descriptors import LearnedDescriptors, episode_features
from .islands import (ISLANDS, Archipelago, below_competence_floor,
                      curriculum_for, floor_rank, island_score)
from .judge import Judge
from .scout import Scout, novelty_of, scout_features


def _default_workers() -> int:
    return min(4, os.cpu_count() or 1)


def _torch_importable() -> bool:
    import importlib.util
    return importlib.util.find_spec("torch") is not None


@dataclass
class SearchConfig:
    """Everything adjustable about a run.

    The defaults are the configuration every stored run launched with
    (ROADMAP B1, the user 2026-10-12): batch 16, ``min(4, cores)`` workers,
    the shared policy on when torch is installed, 12 reference seeds -- the
    same as ``ops.run search``'s, so a job-path plan that omits a field runs
    what the command line runs.  Until 2026-10-12 a plan that omitted them ran
    batch 4, one process, no shared policy and 20 reference seeds, silently.  ``segment_seconds`` is the main
    cost/fidelity dial: halving it roughly halves the run time and roughly
    doubles the variance of every Tier-1 score.
    """

    generations: int = 200
    batch: int = 16  # candidates per generation
    seed: int = 0

    #: Worker processes stepping machines in parallel, ``min(4, cores)``.  1 is
    #: the single-process path.
    #:
    #: Measured on this machine: 16 workers of 8 machines return 12.7x the
    #: throughput of one worker of 8, at 26% more wall per worker, because only
    #: half of a batched step is the GPU and that half is host-side marshalling
    #: rather than kernel time.  See ``envs/actors.py`` for the table.
    #:
    #: Note the interaction with ``batch``: a shard smaller than ``min_shard``
    #: pays a batch's fixed cost for almost no work, so the pool never makes
    #: more shards than ``batch // min_shard``.  Using twenty cores means
    #: raising ``batch``, which is a search-design decision, not a throughput
    #: one -- so it is left to the caller rather than done here.
    workers: int = field(default_factory=_default_workers)
    #: 2 with a queue of two shards per worker, since 2026-10-03.  On random
    #: bodies 4 shards of 4 were the swept optimum (31.7 s, against 1x16 72.2,
    #: 2x8 47.6, 8x2 51.8, 16x1 93.3); on late, rotor-heavy bodies a design's
    #: cost is heavy-tailed and 8 shards of 2 pulled by 4 workers take 0.875x
    #: the 4x4 wall, faster on 3/3 batches (``experiments/budget_sweetspot``).
    #: Never 8 at ``batch`` 16: one Tier-0 rejection makes ``15 // 8 == 1``,
    #: one shard in the parent, every worker idle.
    min_shard: int = 2
    #: The shard queue (ROADMAP AJ; ``envs.actors.plan_shards``): shards per
    #: worker, and whether machines are assigned by predicted cost
    #: (``envs.actors.shard_cost``, rotors) instead of by position.  On by
    #: default since 2026-10-03; 1.0 and False are the pool every run up to
    #: arch46 used.  Pool shape changes no score.
    pool_per_worker: float = 2.0
    #: AK's funnel.  ``None`` refines every candidate, as every run has.  A
    #: number ``m`` refines only a candidate whose noise-free score, filed
    #: against the archive as it stands, is at least ``(1 - m)`` of its cell's
    #: incumbent (an empty cell always qualifies): the ones a refinement step
    #: could move across a placement boundary.  The rest skip the steps and
    #: leave the batch, which is where the saving is.  Set from the ``stages``
    #: telemetry (``placement_changed`` against ``refined``), not before.
    controller_refine_funnel: float | None = None
    #: ROADMAP Y/O: step each transition probe's start back from its interface,
    #: and the air launch down from 30 m, as the population learns to cross
    #: and to hold height (``curriculum.DistanceCurriculum``).  On by default since
    #: 2026-10-05 (the user's call); with the measured crossing rates it holds at
    #: back 0 and a 30 m launch until evidence arrives.  Off: every probe
    #: starts where it always has.  **Changes what every transition and air
    #: score means** from the first step on, and every step is published as a
    #: ``distance_step`` event.  Its numbers are parameters until crossing rates
    #: by distance have been measured.
    distance_curriculum: bool = True
    distance_step: float = 0.5
    distance_advance_share: float = 0.5
    distance_window: int = 200
    pool_balance: bool = False
    #: Weight of the command-rate penalty on every competence (ROADMAP item Y:
    #: a controller chattering at the control rate).  0 = off, which is the
    #: baseline; `command_rate` and `command_reversal` are published either
    #: way, so the weight can be set from a measured distribution.
    action_rate_penalty: float = 0.0

    # Fidelity
    segment_seconds: float = 8.0
    identify_axes_every: int = 1  # re-identify a child's axes this often
    tier0_gate: float = -0.85  # reject below this structural margin
    #: Visits per island between Tier-2 verifications.  With eight islands each
    #: firing yields three critic labels per island, so 15 gave 24 labels per 120
    #: generations: arch47 reached the critic's 60-label minimum at gen 243 and
    #: ended with 120.  5 reaches it by about gen 87 for ~+2 h of verification
    #: (measured 13 min per round of eight, 2026-10-05).
    tier2_every: int = 5
    #: Seconds of the single long leg run on promotion candidates before the
    #: Tier-2 mission.  Zero disables it.  See ``envs.evaluate.evaluate_tier1_5``
    #: for why 60 and why only here.
    tier1_5_seconds: float = 60.0
    #: Run one Tier-2 leg in every medium the mission never reached, for the
    #: critic's labels only (``evaluate_tier2(label_all_media=...)``).  Up to
    #: two extra compressed legs per promotion; ARCH46_SPEC §2b.
    tier2_label_all_media: bool = True
    #: Draws each candidate is scored at before it is placed; the median one
    #: (by summed medium competence) is placed (ROADMAP M3).  1 = one draw, as
    #: every run to date.  Not combinable with ``controller_refine_steps``.
    placement_draws: int = 1
    #: Each candidate is evaluated on its own task draw, not the generation's
    #: (ROADMAP M2, 2026-10-08).  Off reproduces the shared draw of every run
    #: up to arch48; water and land scores are not comparable across it.
    draw_per_candidate: bool = True
    #: Slots of each generation's ``batch`` spent re-running archived
    #: representatives at a fresh seed (ROADMAP N11).  0 = off, every run to
    #: arch50; arch51: 4 of batch 16, Extract-ME's 25%.
    reeval_per_generation: int = 0
    #: Draws an elite's buffer keeps; its score is the lower median (N11).
    reeval_depth: int = 8
    #: Which path scores Tier-1 (IMPL_1010 A6).  "batched": ``evaluate_tier1_batch``
    #: at one draw, every run to date.  "device": air and water also run on the
    #: MJWarp path at ``k_mean`` draws at the policy mean (+ ``k_sampled``
    #: sampled), placed on the pooled mean of every draw the design has had
    #: (§D answer 3); land and the crossings stay on the batched pass at K = 1
    #: until A4b, and each result records which path scored each medium.
    evaluator: str = "batched"
    #: Draws at the policy mean per candidate and per re-evaluation ("device").
    k_mean: int = 50
    #: Sampled draws per candidate ("device"); recorded, not yet fed to PPO.
    k_sampled: int = 10
    #: CUDA streams the device bodies are launched on (D-A5 pending).
    device_streams: int = 4

    # Controller refinement.  Each step is one extra batched Tier-1 for the
    # whole generation, so a generation costs (1 + steps) evaluations.
    controller_refine_steps: int = 0  # (1+1)-ES steps per candidate; 0 = inherit only
    #: 0.30 from 2026-09-01 through arch50; 0.0 from ARCH51_SPEC:
    #: ``mission_fraction`` is zero for 97-100% of every island's window
    #: (ROADMAP N2), so the term decided nothing and cost 0.3 of the scale.  The
    #: field stays for resumes and the job path.
    #:
    #: Share of the archive's scalar that is the mission itself, as a
    #: population quantile, rather than the island/curriculum blend.  Measured
    #: over arch31: at 0.0 (which is what every run before 2026-09-01 was)
    #: corr(archive fitness, mission_fraction) = 0.159 and the search traded
    #: 36% of its energy fraction for 32% more competence, because energy is a
    #: factor of the mission and appeared nowhere in the score.
    mission_weight: float = 0.0
    #: Weight on the potential-based shaping term in the PPO reward.  Zero
    #: reproduces the terminal-only reward every run before 2026-09-01 used.
    #: Shaping of this form cannot change what is optimal (Ng, Harada & Russell
    #: 1999); it changes only when credit arrives, which for a scalar delivered
    #: once every 161 decisions is the whole problem.
    reward_shaping: float = 0.2
    #: Weight of the unclipped air pair mean in the shared policy's air return
    #: (``ppo.learner_reward``).  0 is off: every return byte-identical to
    #: arch51's.  ROADMAP 2026-10-20 air list item 1: the archive credits air
    #: only once a design turns, so the learner's air return was 0 throughout
    #: arch48 and arch51; the pair mean is <= 0 for any non-reader, so it is a
    #: gradient a still machine cannot climb.  Archive scoring is untouched.
    air_turn_reward: float = 0.0
    #: Bins per learned descriptor axis.  Four axes at 8 bins is 4096 cells per
    #: island and 24,576 across six -- 2.6x arch31's *entire* evaluation budget
    #: of 9,620, so 81.9% of surviving cells were never improved on and
    #: MAP-Elites degenerated into novelty sampling.  An archive has to be
    #: scaled to the budget that will be spent filling it.
    descriptor_bins: int = 5
    controller_refine_sigma: float = 0.1  # perturbation scale on policy weights
    #: Refinement steps spent on an elite at the moment it is promoted to
    #: Tier-2.  Refining every candidate every generation costs a full batched
    #: evaluation per step and was left at zero for that reason; promotion is
    #: where the search has already decided a design is worth spending on, and
    #: there are at most three per verification round.  So the cost is bounded
    #: by promotions rather than by population, which is what makes a nonzero
    #: default affordable.
    promotion_refine_steps: int = 6
    #: How promotion spends ``promotion_refine_steps`` trials per elite: True,
    #: one (1+lambda) step, every trial of every promoted elite in one batch
    #: (IMPL_1010 P2); False, the serial (1+1) steps every run to arch50 used.
    promotion_refine_parallel: bool = True
    policy_hidden: int = 0
    n_modes: int = 6

    #: A policy shared by every morphology, trained by PPO on the transitions
    #: the whole generation produces.  It coexists with the per-candidate
    #: policy rather than replacing it: the shared one supplies competence that
    #: generalises across bodies, the per-candidate (1+1)-ES adapts to the one
    #: body it lives on, and the two intents are summed.  Per-candidate PPO is
    #: not an option -- see learning/ppo.py for the arithmetic.
    use_shared_policy: bool = field(default_factory=_torch_importable)
    shared_hidden: int = 64
    #: Initial ``log_std`` of the shared policy's Gaussian, learned from there.
    #: -0.5 (std 0.61) is every run to arch54; on a glider it keeps 3.5% of
    #: sampled rollouts aloft through the turn command, -2.5 keeps 40%
    #: (`experiments/air_turn_bar/README.md`, exploration read, 2026-10-22).
    shared_log_std: float = -0.5
    shared_lr: float = 1e-3
    shared_epochs: int = 10
    shared_minibatch: int = 2048
    #: Stop an update once it has moved the policy this far.  Without it,
    #: raising the rate is how a policy gets destroyed.
    shared_target_kl: float = 0.015
    #: Entropy bonus.  Zero -- which is what every run so far used -- lets the
    #: log-std collapse early and the policy stop exploring while the search is
    #: still handing it new morphologies every generation.
    shared_ent_coef: float = 0.01
    #: Which estimator trains the shared policy (ROADMAP N).  ``"ppo"`` is
    #: every run to date.  ``"ppo+grpo"`` adds ``grpo_bodies`` x ``grpo_group``
    #: learning-only rollouts per generation whose advantage is relative to
    #: the body's own other attempts; ``"grpo"`` trains on those alone.  The
    #: ordinary rollouts are still collected under both, because they are the
    #: generation's scores.  Built 2026-10-03, off by default: whether the
    #: shared policy carries any weight is item R's question, not this one's.
    shared_learner: str = "ppo"
    #: Rollouts of one body per group.  At least 2: a group of one has no mean.
    grpo_group: int = 4
    #: Bodies given a group each generation, drawn without replacement from the
    #: ones that passed Tier-0.  Cost is ``grpo_bodies * grpo_group`` extra
    #: machines through one batched Tier-1, with no identification.
    grpo_bodies: int = 4
    #: Fill the GRPO groups from bodies whose air pair was measurable in this
    #: generation's evaluation (aloft and served through the turn command)
    #: before drawing the rest at random.  Off by default: every stored run
    #: drew uniformly.  On the air island most Tier-0 survivors are not aloft,
    #: a group of such a body carries no signal about the command, and
    #: arch56's elites read it at chance per draw (`experiments/air_turn_bar`,
    #: 2026-10-23).  Learning-only: the archive is untouched.
    grpo_measurable_first: bool = False
    #: Anneal the learning rate linearly to zero over the run.  arch33's policy
    #: hit the KL ceiling on 88% of its updates past generation 450 and its
    #: parameter trajectory was anti-correlated step to step, which is the
    #: signature a fixed rate produces on its own.
    shared_lr_anneal: bool = True

    # Seeding
    n_reference_seeds: int = 12
    n_random_seeds: int = 8

    # Output
    run_dir: str = "runs/latest"
    checkpoint_every: int = 20
    #: Every island's archive is exported to ``snapshots/`` this often, in
    #: generations; 0 turns it off.  arch44 kept only its final state, so the
    #: rotor-against-flapping split could not be read by generation.
    snapshot_every: int = 50

    #: Learn the archive's axes from behaviour instead of using the hand-picked
    #: four.  ``BD_AXES`` was a list I wrote -- log mass, density ratio, air
    #: competence, water competence -- and each entry silently decided what the
    #: search would consider a different *kind* of machine.  Two designs that
    #: differ in a way none of those axes captures collide in one cell and one
    #: is thrown away, so the axes bound what can be found in exactly the way a
    #: fixed part taxonomy bounds what can be built.
    #:
    #: With this on, a generic 16-feature behaviour vector is recorded from
    #: every episode and a projection of it is fitted from the run's own data
    #: (AURORA, Cully 2019).  The system decides what behavioural difference
    #: means, and the definition moves as the population moves.
    learned_axes: bool = True
    descriptor_refit_every: int = 400
    #: ROADMAP item P: keep the learned axes when a refit would reproduce them
    #: (subspace overlap at or above this), so the archive is not re-binned and
    #: loses nothing.  0 = off; the overlap is recorded on every refit event
    #: either way.  0.95 from 2026-10-03 (ARCH46_SPEC §3): on arch45's 33
    #: refits it skips 19 and avoids 1601 of 3066 cell merges; arch45 and every
    #: earlier run used 0.
    descriptor_keep_if_overlap: float = 0.95
    #: The gait-gain channel (``control.cpg.GAIN_RANGE``): one more output on
    #: every per-candidate policy and one more action on the shared one, a
    #: factor on the commanded amplitude, so stopping and throttling are in the
    #: action space.  Changes both policies' shapes, so nothing trained without
    #: it transfers.  Off by default: every stored run was scored without it.
    gait_gain: bool = False
    #: Below the competence floor, an island that reads air keeps the design
    #: that stayed aloft through more of its air segment (``islands.floor_rank``)
    #: instead of first-come.  Not a score: fitness stays 0 and ranking above
    #: the floor is untouched.  On by default since 2026-10-21 (the user): it
    #: kept the gannet lineage in arch52-54 at no measured cost, where arch51
    #: lost its only glider at gen 0 (`experiments/air_turn_bar/README.md`).
    #: ``--no-floor-tiebreak`` reproduces arch51's admission.
    floor_tiebreak: bool = True
    #: Lets the search make lifting surfaces flexible: the ``wing_compliance``
    #: operator (``core.genome.OPTIONAL_OPERATORS``) joins every island's
    #: bandit, and it sets ``Part.pitch_compliance``, a passive pitch hinge
    #: (``core.mjcf.passive_pitch_spring``).  Off by default: without it the
    #: operator set and every seeded draw over it are those of earlier runs, and
    #: no design can become flexible.  A design that is already flexible
    #: (seeded, migrated, resumed) compiles flexible either way.
    wing_compliance: bool = False
    event_sample: int = 1

    # --- the archipelago ---------------------------------------------------
    #: Which islands to run.  Each has its own archive, curator and curriculum,
    #: and its own objective; the judge, the auditor and the critic are shared,
    #: because a standard that differs per island is not a standard and a model
    #: of the gap between cheap and expensive evaluation is the same model
    #: wherever the design came from.
    islands: tuple = tuple(ISLANDS)
    migrate_every: int = 60
    n_migrants: int = 2

    # --- the judge ---------------------------------------------------------
    judge_quantile: float = 0.9
    judge_update_every: int = 50

    # --- the critic --------------------------------------------------------
    use_critic: bool = True
    critic_refit_every: int = 40

    # --- the auditor -------------------------------------------------------
    #: Designs audited per review, chosen by the critic's suspicion where it has
    #: one and by fitness where it does not.
    audit_every: int = 30
    #: Continue a run in ``run_dir`` instead of starting over.
    resume: bool = False
    audits_per_review: int = 2

    #: Stop cleanly if the search's own resident set crosses this, in MB.
    #: 0 disables the check.
    #:
    #: arch35 was killed by the kernel OOM handler at generation 495 of 900,
    #: twelve hours in, holding 2.7 GB across the parent and four workers while
    #: something else on the machine took the last of it.  405 generations and
    #: eleven hours were lost because the process was killed rather than asked
    #: to stop: a checkpoint had been written at 10:36 and the run simply never
    #: continued from it.  A clean stop that resumes is worth far more than an
    #: OOM kill that does not, so the run watches its own footprint and gets out
    #: while it still can.
    memory_ceiling_mb: int = 0

    # --- the scout ---------------------------------------------------------
    #: Predicts a lineage's future lift, so a design that scores badly now but
    #: is going somewhere is not bred out by a selection pressure that can only
    #: see the present.
    use_scout: bool = True
    scout_horizon: int = 40
    scout_reserve: float = 0.15

    def __post_init__(self) -> None:
        # Refused here, before a launch, rather than inside the first
        # generation: there the error is caught per generation, every batch is
        # credited "rejected", and a run of empty archives exits cleanly.
        if int(self.placement_draws or 1) > 1 and int(self.controller_refine_steps or 0) > 0:
            raise ValueError("placement_draws > 1 with controller_refine_steps > 0 is "
                             "not built: refinement's trials are scored on one draw")
        if self.evaluator not in ("batched", "device"):
            raise ValueError(f"evaluator must be 'batched' or 'device', not {self.evaluator!r}")
        if self.evaluator == "device":
            if int(self.placement_draws or 1) > 1:
                raise ValueError("placement_draws > 1 with evaluator 'device' is not built: "
                                 "the device places on the pooled mean of its k_mean draws")
            if int(self.k_mean) < 1 or int(self.k_sampled) < 0:
                raise ValueError("evaluator 'device' needs k_mean >= 1 and k_sampled >= 0")


@dataclass(eq=False)
class SearchState:
    #: The island currently being worked on.  ``archive`` and ``curator`` are
    #: kept as properties pointing at it so that every existing caller, test and
    #: report keeps working against what is now one island of several.
    telemetry: Telemetry
    config: SearchConfig
    rng: np.random.Generator
    archipelago: Archipelago = None  # type: ignore[assignment]
    curricula: dict = field(default_factory=dict)
    judge: Judge = None  # type: ignore[assignment]
    auditor: Auditor = None  # type: ignore[assignment]
    critic: Critic | None = None
    scout: Scout | None = None
    island: str = "generalist"
    started: float = field(default_factory=time.time)
    evaluated: int = 0
    tier0_rejected: int = 0
    descriptors: LearnedDescriptors | None = None
    spec: MissionSpec | None = None
    #: Bars the judge has raised since the last audit review.  Held so the
    #: auditor can veto a tightening that turned out to rest on a design it
    #: subsequently invalidated.
    judge_moves: list = field(default_factory=list)
    #: Worker processes, or None for the single-process path.  Created by
    #: ``run_search`` and closed when it returns.
    pool: object = None
    #: How many generations each island has been the active one.
    #:
    #: Every periodic job used to fire on ``gen % N``, and the island rotates
    #: once per generation, so with six islands (the count then; eight since
    #: 2026-10-03) any N sharing a factor with six could only ever fire on a
    #: subset of them: ``tier2_every = 15`` reaches
    #: islands 0 and 3, ``audit_every = 30`` reaches island 0 alone.  Four
    #: islands had never had a design verified at full fidelity in any run, and
    #: every audit in arch30, arch31 and arch33 landed on ``air``.  Counting
    #: visits per island removes the aliasing without changing the global rate:
    #: an island fires every ``N`` of its own visits, which is one firing every
    #: ``N`` generations across the archipelago, exactly as before.
    island_visits: dict = field(default_factory=dict)
    #: The policy shared by every morphology, or None when not in use.
    shared: object = None
    #: ``DistanceCurriculum`` when ``distance_curriculum`` is on (ROADMAP Y/O).
    distance: object = None
    shared_opt: object = None
    #: The stream PPO draws its minibatch order from.  Separate from ``rng``,
    #: which draws evaluation seeds: mixing them would make the number of
    #: gradient steps in a generation change which body the next one breeds.
    #: Seeded from ``cfg.seed`` and checkpointed, because ``ppo_update`` used to
    #: shuffle with the process-global legacy ``RandomState`` -- seeded by
    #: nothing, saved by nothing -- while this trainer declared
    #: ``deterministic=True``.
    learner_rng: object = None
    #: The generation the loop actually stopped at, and why, when it stopped
    #: before ``cfg.generations``.  None for a run that went to the end.  Read
    #: by the job layer, which has to tell a run that finished from one that was
    #: paused -- the archives look the same either way.
    stopped_at: int | None = None
    stop_reason: str | None = None

    @property
    def archive(self) -> Archive:
        return self.archipelago.archives[self.island]

    @property
    def curator(self) -> Curator:
        return self.archipelago.curators[self.island]

    @property
    def curriculum(self) -> Curriculum:
        return self.curricula[self.island]


# --------------------------------------------------------------------------


def _controller_for(pheno, genome: Genome, cfg: SearchConfig, inherited=None):
    """Build a controller, reusing the parent's weights when the shape allows.

    A mutation that adds a joint changes the CPG parameter count, so inherited
    weights only transfer when the policy's input and output shape is unchanged.
    When it is not, the child starts from zeros -- which with a tanh output means
    "command nothing", i.e. fall back to the raw pattern generator rather than to
    random flailing.
    """
    policy = Policy(n_obs=TriphibianEnv.OBS_DIM, n_modes=cfg.n_modes, hidden=cfg.policy_hidden,
                    gain=bool(getattr(cfg, "gait_gain", False)))
    if inherited is not None and len(inherited) == policy.n_weights:
        policy.weights = np.asarray(inherited, float).copy()
    return policy


def evaluate_candidate(
    genome: Genome,
    cfg: SearchConfig,
    *,
    inherited_policy=None,
    identify: bool = True,
    spec: MissionSpec | None = None,
    seed: int = 0,
    bases=None,
):
    """Tier-0 gate then Tier-1.  Returns ``(phenotype, result, controller)``."""
    pheno = build(genome)
    t0 = evaluate_tier0(pheno, spec)
    if pheno.report.gate_margin < cfg.tier0_gate or t0.mission_fraction <= 0.0:
        return pheno, t0, None

    policy = _controller_for(pheno, genome, cfg, inherited_policy)
    ctrl = Controller(params=None, policy=policy, bases=bases or None)  # params filled by the env
    result = evaluate_tier1(
        pheno,
        spec=spec,
        controller=ctrl,  # see evaluate_candidates: identify is not a policy switch
        segment_seconds=cfg.segment_seconds,
        identify_axes=identify,
        seed=seed,
    )
    return pheno, result, ctrl


_WARNED_CPU = False


class GenerationCost:
    """Where one generation's wall time and physics steps went.

    arch44 took 120 s a generation over its first fifty and ~320 s after, and
    its telemetry could not say which part grew: it recorded ``elapsed`` and
    nothing per phase, the size of the designs it evaluated, or how many of the
    scheduled physics steps were taken (experiments/perf/NOTES.md, 2026-10-01).

    ``seconds`` is wall time per phase.  The generation loop marks the end of
    each of its phases with `lap`, so the undotted phases partition the
    generation in order; a name with a dot is part of the phase before the dot
    ("evaluate.main" is inside "evaluate").  ``untimed`` is the generation's
    wall time minus the undotted phases.  ``steps`` sums
    ``MissionResult.steps`` per evaluation call ("main", "rescore", "refine")
    and part.  ``designs`` is the size of what reached Tier 1.
    """

    def __init__(self):
        self.seconds: dict[str, float] = {}
        self.steps: dict[str, int] = {}
        self.sizes: list[tuple[int, int]] = []
        self.started = self._mark = time.perf_counter()

    def lap(self, name: str) -> None:
        """Charge the time since the previous lap (or the start) to ``name``."""
        now = time.perf_counter()
        self.seconds[name] = self.seconds.get(name, 0.0) + now - self._mark
        self._mark = now

    @contextmanager
    def phase(self, name: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - t

    def count(self, call: str, results) -> None:
        for r in results:
            for part, n in (getattr(r, "steps", None) or {}).items():
                key = f"{call}.{part}"
                self.steps[key] = self.steps.get(key, 0) + int(n)

    def size(self, pheno) -> None:
        self.sizes.append((len(pheno.segments), int(pheno.n_actuated)))

    def report(self, wall: float | None = None) -> dict:
        if wall is None:
            wall = time.perf_counter() - self.started
        timed = sum(v for k, v in self.seconds.items() if "." not in k)
        seconds = {k: round(v, 2) for k, v in sorted(self.seconds.items())}
        seconds["untimed"] = round(wall - timed, 2)
        out = {"seconds": seconds, "steps": dict(sorted(self.steps.items()))}
        if self.sizes:
            bodies = [b for b, _ in self.sizes]
            dof = [d for _, d in self.sizes]
            out["designs"] = {
                "n": len(self.sizes),
                "bodies_mean": round(float(np.mean(bodies)), 2),
                "bodies_max": max(bodies),
                "dof_mean": round(float(np.mean(dof)), 2),
                "dof_max": max(dof)}
        return out


def _phase(cost, name):
    """``cost.phase(name)``, or nothing when no one is counting."""
    return cost.phase(name) if cost is not None else nullcontext()


def _warn_cpu_fallback() -> None:
    """Say once, on stderr, that this run is not using the GPU.

    Printed rather than warnings.warn because a search run's stderr is what
    gets read afterwards, and the default warning filter shows a given warning
    once per location and then hides it.
    """
    global _WARNED_CPU
    if _WARNED_CPU:
        return
    _WARNED_CPU = True
    import sys

    from ..envs import batchroll
    print(
        "\n*** GPU fluid kernel not usable; this run is on the CPU. ***\n"
        f"    reason: {batchroll.UNAVAILABLE_REASON}\n"
        "    The batched path runs with the numpy fluid (HostFluid): same\n"
        "    search, same shared policy, several times slower per step.\n"
        "    Every timing and wall-clock estimate below is the CPU path.\n",
        file=sys.stderr, flush=True)


def evaluate_candidates(
    genomes,
    cfg: SearchConfig,
    *,
    inherited=None,
    identify=True,
    spec: MissionSpec | None = None,
    seeds=None,
    shared=None,
    buffer=None,
    pool=None,
    log: dict | None = None,
    select=None,
    cost: GenerationCost | None = None,
    bases=None,
):
    """Tier-0 gate then a shared Tier-1 for the whole group.

    Same contract as ``evaluate_candidate`` but for a list, returning one
    ``(phenotype, result, controller)`` per input in the same order.  Falls back
    to the per-candidate path when the GPU extension is not importable, so a
    CPU-only checkout behaves exactly as it did -- but says so, once, loudly.
    The fallback used to be silent, and a search launched without the extension
    on sys.path ran to completion on the CPU looking entirely normal.

    The Tier-0 gate is applied first and independently, as it is per candidate:
    a genome that fails it never reaches Tier-1 and never joins the batch, which
    also keeps the batch free of designs that would only waste device memory.

    ``log`` receives the main evaluation's wall and ``_refine_controllers``'
    record, with ``pre`` keyed by the candidate's index in ``genomes``.
    """
    import time as _time

    from ..envs import batchroll

    k = len(genomes)
    inherited = inherited or [None] * k
    seeds = seeds or [0] * k
    bases = bases or [None] * k
    out = [None] * k
    # One bool for the group, or one per genome: the generation's
    # `identify_axes_every` cadence (ROADMAP AN).
    wants = (list(identify) if isinstance(identify, (list, tuple))
             else [bool(identify)] * k)

    # Build and gate one at a time.  A genome that will not build is one dead
    # candidate, not a dead group -- as a list comprehension here would have
    # made it.  That distinction is invisible in the generation loop, which
    # catches the exception and credits the whole batch as rejected, but it is
    # fatal during seeding: one bad random genome would leave every island
    # empty and the run would proceed against a blank archive.
    phenos: list = [None] * k
    passed = []
    with _phase(cost, "evaluate.tier0"):
        for i, g in enumerate(genomes):
            try:
                pheno = build(g)
                t0 = evaluate_tier0(pheno, spec)
            except Exception:
                continue
            phenos[i] = pheno
            if pheno.report.gate_margin < cfg.tier0_gate or t0.mission_fraction <= 0.0:
                out[i] = (pheno, t0, None)
            else:
                passed.append(i)

    if not passed:
        return out

    if not batchroll.AVAILABLE:
        # The same batched path, with the numpy fluid (`batchroll.HostFluid`).
        # Until 2026-10-12 this branch scored each candidate alone in the
        # parent, and the shared policy saw none of it.
        _warn_cpu_fallback()

    ctrls = []
    for i in passed:
        policy = _controller_for(phenos[i], genomes[i], cfg, inherited[i])
        ctrls.append(Controller(params=None, policy=policy, bases=bases[i] or None))

    # Each candidate faces its own draw (ROADMAP M2): one draw shared by the
    # generation made every water and land score a measurement of that draw,
    # and the archive kept the best of 16 on it (PAPERS_2610 §3).  Off, the
    # first candidate's seed is shared, as it was until 2026-10-08.
    if getattr(cfg, "draw_per_candidate", True):
        draw = [int(seeds[i]) for i in passed]
    else:
        draw = int(seeds[passed[0]])
    t0 = _time.perf_counter()
    with _phase(cost, "evaluate.main"):
        results = _batched(
            pool, [phenos[i] for i in passed], spec=spec,
            shared=shared, buffer=buffer, n_modes=cfg.n_modes,
            # The controller goes in whether or not axes are being identified.
            # These used to be the same switch -- `None if identify else c` --
            # and since identify_axes_every defaults to 1, that made it None
            # always, so no evaluation in the search ever ran a policy.
            # Identifying a body's mobility axes and driving it with a policy
            # are independent; the batched evaluator has always accepted both
            # in one call.
            controllers=ctrls,
            segment_seconds=cfg.segment_seconds,
            identify_axes=[wants[i] for i in passed],
            seed=draw)
    if cost is not None:
        cost.count("main", results)

    if log is not None:
        log["main_wall"] = round(_time.perf_counter() - t0, 3)
        # The evaluation seed fixes the scatter and the task every machine in
        # the call faced; the GRPO rollouts must face the same (ROADMAP N).
        log["seed"] = int(seeds[passed[0]])
        log["seeds"] = {i: (draw[slot] if isinstance(draw, list) else draw)
                        for slot, i in enumerate(passed)}
    results = _refine_controllers(
        [phenos[i] for i in passed], ctrls, results, cfg,
        spec=spec, seed=draw, shared=shared, pool=pool, log=log,
        select=(None if select is None
                else lambda slot, r: select(passed[slot], phenos[passed[slot]], r)),
        cost=cost, placement=True)
    if log is not None and "pre" in log:
        log["pre"] = {i: log["pre"][slot] for slot, i in enumerate(passed)}

    if getattr(cfg, "evaluator", "batched") == "device":
        # IMPL_1010 A6: air and water at k_mean + k_sampled draws on the device,
        # on the bases the batched pass above identified (or was handed), each
        # candidate's draw 0 its own eval_seed.  The batched pass stays: it
        # identifies, feeds the PPO buffer, and scores land and the crossings.
        t0 = _time.perf_counter()
        with _phase(cost, "evaluate.device"):
            results = _device_score(
                [phenos[i] for i in passed], ctrls, results, cfg, spec=spec,
                seeds=(draw if isinstance(draw, list) else [draw] * len(passed)),
                shared=shared)
        if log is not None:
            log["device_wall"] = round(_time.perf_counter() - t0, 3)

    for slot, i in enumerate(passed):
        out[i] = (phenos[i], results[slot], ctrls[slot])
    return out


#: Score the noise-free re-score and the first refinement step in one batch.
#: The trials of step one are drawn from the incoming weights and a generator
#: of their own, and are compared with the re-score only afterwards, so
#: nothing in step one waits on the re-score.  Both are deterministic, and a
#: machine's score does not depend on what shares its batch (asserted by
#: `test_search`; the policy's side by `MEAN_MIN_ROWS` in `learning/ppo.py`),
#: so one call of 2k machines returns exactly what two calls of k did: one
#: fewer trip through the pool per generation, and shards twice as wide.
MERGE_FIRST_REFINE = True


def _refine_controllers(phenos, ctrls, results, cfg, *, spec, seed,
                        steps: int | None = None, shared=None, pool=None,
                        log: dict | None = None, select=None,
                        cost: GenerationCost | None = None, placement: bool = False):
    """Local search on policy weights, every candidate advanced in one batch.

    A (1+1) evolution strategy: perturb, evaluate, keep the perturbation if the
    mission fraction improved.  It is the cheapest thing that is honestly a
    search, and more importantly it is the shape the GPU wants -- one perturbed
    weight vector per candidate means each refinement step is a single batched
    evaluation, the same call the generation itself uses.  A per-candidate
    CMA-ES would need one batch per candidate per step and would not fit.

    Refinement never re-identifies axes.  The bases were measured on these exact
    bodies in the call above and are already on the controllers; identification
    is per-machine and sequential, so repeating it every step would cost more
    than the refinement.

    Weights start at zero for a candidate whose shape did not match its parent,
    and a zero policy commands nothing -- so a refinement step is also the only
    thing that ever gives such a candidate a non-zero controller.

    ``log``, when given, receives what AK needs to decide whether the steps are
    worth their cost: the wall of the re-score and of each step, how many
    trials each step accepted, and ``pre`` -- the results the steps started
    from -- so the caller can ask whether they changed where a design lands.
    Nothing it records changes what is returned.

    ``select(slot, result)``, when given, is asked after the re-score which
    candidates to refine (AK's funnel); the others keep their re-scored result
    and are left out of every step's batch.  Without it every candidate is
    refined, and the batch is the whole group, as it always was.
    """
    import time as _time

    if steps is None:
        steps = int(getattr(cfg, "controller_refine_steps", 0))
    if not ctrls:
        return results

    # Re-score without the exploration noise before anything is kept.
    #
    # ``results`` arrives from the generation's own rollout, which samples the
    # shared policy because that rollout is also the learning data.  Measured
    # over five repeats of eight bodies: sampling puts a 33% relative standard
    # deviation on mission_fraction and 28% on the crossing fraction, and
    # because MAP-Elites keeps the best score a cell has seen, that variance
    # becomes a bias -- best-of-five sits 63% above the mean, with no design
    # merit in the difference.  Scoring at the policy's mean is reproducible to
    # the last bit (measured sd 0.00000).
    #
    # It also makes the (1+1)-ES below a fair comparison: its trials are scored
    # without noise, so leaving the incoming sampled number as the baseline
    # would ask every trial to beat whatever the noise happened to add.
    #
    # The cost is one batched evaluation per generation, which is why it is
    # spent only when there is a shared policy to be noisy.
    sigma = float(getattr(cfg, "controller_refine_sigma", 0.1))
    # ``seed`` is one int, or one per candidate (``draw_per_candidate``); each
    # trial is scored on its candidate's own draw, as the re-score is.
    per = isinstance(seed, (list, tuple))
    rng = np.random.default_rng((int(seed[0]) if per else int(seed)) ^ 0x9E3779B9)
    # AK's funnel, decided on the re-scored results; ``None`` refines everyone.
    chosen = None

    def draw():
        trials, sizes = [], []
        for i, c in enumerate(ctrls):
            w = c.policy.weights if c.policy is not None else None
            if w is None or w.size == 0 or (chosen is not None and not chosen[i]):
                trials.append(c)
                sizes.append(None)
                continue
            step = rng.normal(0.0, sigma, size=w.shape)
            trial = Controller(params=c.params,
                               policy=_copy_policy(c.policy, w + step),
                               bases=c.bases)
            trials.append(trial)
            sizes.append(step)
        return trials, sizes

    # ``MERGE_FIRST_REFINE``: step one goes into the re-score's batch.  Only
    # without a funnel -- the funnel chooses on the re-scored results, so with
    # one, step one's trials (and the generator's draws) are not known until
    # the re-score is back, and scoring every candidate's trial ahead of the
    # choice would spend exactly what the funnel exists to save.  With a
    # funnel the order is the split one, as it was before the merge.
    k = len(ctrls)
    first = None
    if shared is not None:
        if steps > 0 and MERGE_FIRST_REFINE and select is None:
            trials, sizes = draw()
            if any(s is not None for s in sizes):
                first = trials, sizes
        t0 = _time.perf_counter()
        if first is not None:
            with _phase(cost, "evaluate.rescore_refine"):
                both = batchroll_eval(phenos + phenos, ctrls + first[0], cfg,
                                      spec=spec, seed=(list(seed) * 2 if per else seed),
                                      shared=shared, pool=pool)
            results, first = both[:k], (first[0], first[1], both[k:])
        else:
            with _phase(cost, "evaluate.rescore"):
                results = batchroll_eval(phenos, ctrls, cfg, spec=spec, seed=seed,
                                         shared=shared, pool=pool)
        if cost is not None:
            cost.count("rescore", results)
        if log is not None:
            # When merged, this wall holds step one too, and step one's own
            # entry in ``step_walls`` is 0.0: the sum stays the refinement's
            # whole cost.
            log["rescore_wall"] = round(_time.perf_counter() - t0, 3)
            log["merged_step_one"] = first is not None
    # ``placement``: these results are what the archive places (the
    # generation's candidates), not a promotion's refinement.
    n_draws = int(getattr(cfg, "placement_draws", 1) or 1) if placement else 1
    if n_draws > 1:
        if steps > 0:
            raise ValueError("placement_draws > 1 with controller refinement is not "
                             "built: refinement's trials are scored on one draw")
        results = _place_on_median_draw(phenos, ctrls, results, cfg, n_draws,
                                        spec=spec, seed=seed, shared=shared,
                                        pool=pool, log=log, cost=cost)
    if log is not None:
        log["pre"] = list(results)
        log.setdefault("step_walls", [])
        log.setdefault("accepted", [])
    if steps <= 0:
        return results

    best = [float(r.mission_fraction) for r in results]
    base = list(best)
    if select is not None:
        chosen = [bool(select(i, r)) for i, r in enumerate(results)]
        if log is not None:
            log["funnel"] = [sum(chosen), len(chosen)]
        if not any(chosen):
            return results

    for n in range(steps):
        t0 = _time.perf_counter()
        if n == 0 and first is not None:
            trials, sizes, trial_results = first
        else:
            trials, sizes = draw()
            if all(s is None for s in sizes):
                break
            with _phase(cost, "evaluate.refine"):
                if chosen is None:
                    trial_results = batchroll_eval(
                        phenos, trials, cfg, spec=spec, seed=seed,
                        shared=shared, pool=pool)
                else:
                    # Only the funnel's candidates go into the batch.
                    idx = [i for i, st in enumerate(sizes) if st is not None]
                    got = batchroll_eval([phenos[i] for i in idx],
                                         [trials[i] for i in idx], cfg, spec=spec,
                                         seed=([seed[i] for i in idx] if per else seed),
                                         shared=shared, pool=pool)
                    trial_results = [None] * len(trials)
                    for i, r in zip(idx, got):
                        trial_results[i] = r
        if cost is not None:
            cost.count("refine", [r for r in trial_results if r is not None])

        accepted = 0
        for i, (tr, step) in enumerate(zip(trial_results, sizes)):
            if step is None or tr is None:
                continue
            score = float(tr.mission_fraction)
            if refinement_improves(tr, results[i], best[i]):
                best[i] = score
                ctrls[i].policy = trials[i].policy
                results[i] = tr
                accepted += 1
        if log is not None:
            log["step_walls"].append(round(_time.perf_counter() - t0, 3))
            log["accepted"].append(accepted)

    if log is not None:
        log["refine_base"], log["refine_best"] = base, best
    return results


def refinement_improves(trial, incumbent, best: float) -> bool:
    """Whether a refinement trial replaces its incumbent.

    A higher ``mission_fraction`` does, as always.  At an exact tie -- which is
    where every candidate sits while one medium reads zero, since the mission
    is built on ``min(competences)`` -- the trial is kept when no medium got
    worse and at least one got better on the same draw; until 2026-12-19 a tie
    was a rejection and refinement could not move such a candidate at all
    (docs/TIER2_REVIEW.md).
    """
    score = float(trial.mission_fraction)
    if score != best:
        return score > best
    a = {k: float(s.competence) for k, s in (trial.segments or {}).items()}
    b = {k: float(s.competence) for k, s in (incumbent.segments or {}).items()}
    return bool(a) and a.keys() == b.keys() and all(a[k] >= b[k] for k in a) \
        and any(a[k] > b[k] for k in a)


def placement_draw_seed(seed: int, j: int) -> int:
    """Extra draw ``j`` (1, 2, ...) for a candidate scored at ``seed``."""
    return int(np.random.default_rng([int(seed) & 0x7FFFFFFF, int(j), 0x5D]).integers(1 << 30))


def draw_key(result) -> float:
    """What the median draw is chosen on: the summed medium competences."""
    return float(sum(float(s.competence) for s in (result.segments or {}).values()))


def median_draw(results: list):
    """The result of the median draw by ``draw_key`` (the lower one of two)."""
    order = sorted(range(len(results)), key=lambda i: (draw_key(results[i]), i))
    return results[order[(len(results) - 1) // 2]]


# ------------------------------------------------- K-draw scoring (IMPL_1010 A6)
#
# Placement under ``evaluator == "device"`` is on the pooled mean of every draw
# a design has had: ``k_mean`` at entry, ``k_mean`` more per re-evaluation, no
# lower bound (§D answer 3; Flageat & Cully, arXiv 2302.00463; Extract-QD,
# arXiv 2502.06585).  An elite keeps the sufficient statistics per medium
# (``meta["draw_stats"]``), not the draws.

#: The media the device path scores (A4a); land and the crossings are scored on
#: the batched pass at K = 1 until A4b.
DEVICE_MEDIA = ("air", "water")

#: ``finalise_tier1``'s two clamp outcomes, read back to recompute a pooled
#: result's mission fraction (the batched result does not store ``clamped_any``).
_CLAMP_NOTE = "force limiter engaged (penalised, not disqualified)"
_CLAMP_EXPLOIT = "scored well while outside the fluid model's valid envelope"


def draw_stats(values) -> dict:
    """Sufficient statistics of one medium's draws: ``n``, ``sum``, ``sum_sq``."""
    xs = [float(v) for v in values]
    return {"n": len(xs), "sum": float(sum(xs)), "sum_sq": float(sum(x * x for x in xs))}


def add_draw_stats(a: dict, b: dict) -> dict:
    """Per medium, the statistics of ``a``'s draws and ``b``'s together."""
    out = {}
    for m in sorted(set(a or {}) | set(b or {})):
        x, y = (a or {}).get(m), (b or {}).get(m)
        if x is None or y is None:
            out[m] = dict(x if y is None else y)
            continue
        out[m] = {"n": int(x["n"]) + int(y["n"]), "sum": float(x["sum"]) + float(y["sum"]),
                  "sum_sq": float(x["sum_sq"]) + float(y["sum_sq"])}
    return out


def pooled_mean(s: dict) -> float:
    """A medium's pooled mean from its statistics; 0 with no draws."""
    return float(s["sum"]) / int(s["n"]) if s and int(s["n"]) > 0 else 0.0


def pooled_se(s: dict) -> float:
    """Standard error of the pooled mean, ``sd / sqrt(n)`` (sd with n - 1)."""
    n = int(s["n"]) if s else 0
    if n < 2:
        return 0.0
    var = max(float(s["sum_sq"]) - float(s["sum"]) ** 2 / n, 0.0) / (n - 1)
    return float(np.sqrt(var / n))


def result_draw_stats(result) -> dict:
    """The draws ``result`` carries: its ``draw_stats`` when the device scored it,
    otherwise one draw per medium from its segments."""
    st = getattr(result, "draw_stats", None)
    if st:
        return {m: dict(v) for m, v in st.items()}
    return {m: draw_stats([float(s.competence)]) for m, s in (result.segments or {}).items()}


def pooled_result(result, stats: dict):
    """``result`` with each medium's competence the pooled mean of ``stats``, and
    its mission fraction recomputed from them by ``finalise_tier1`` (the same
    rule the evaluators use).  The other numbers are ``result``'s own draw's."""
    import copy as _copy

    from ..envs.triphibian import MissionResult

    out = _copy.copy(result)
    out.segments = {m: _copy.copy(s) for m, s in (result.segments or {}).items()}
    for m, s in out.segments.items():
        if m in stats:
            s.competence = pooled_mean(stats[m])
    out.draw_stats = {m: dict(v) for m, v in stats.items()}
    if isinstance(out, MissionResult) and out.tier > 0:
        from ..envs.evaluate import finalise_tier1
        clamped = _CLAMP_NOTE in (result.notes or []) or result.exploit == _CLAMP_EXPLOIT
        out.notes = [n for n in (result.notes or []) if n != _CLAMP_NOTE]
        out.exploit = ""
        finalise_tier1(out, clamped)
    return out


def _device_eval(phenos, ctrls, cfg, *, spec, seeds, shared):
    """``evaluate_tier1_device`` at the config's K; one ``DeviceDraws`` per body."""
    from ..envs.devroll.rollout_wp import evaluate_tier1_device
    return evaluate_tier1_device(
        phenos, controllers=ctrls, seeds=[int(s) for s in seeds], k_mean=int(cfg.k_mean),
        k_sampled=int(cfg.k_sampled), spec=spec, segment_seconds=cfg.segment_seconds,
        shared=shared, streams=int(getattr(cfg, "device_streams", 1)), keep_records=False)


def _device_score(phenos, ctrls, results, cfg, *, spec, seeds, shared):
    """The batched results with air and water replaced by the pooled mean of the
    device's ``k_mean`` draws (draw 0 = each candidate's own seed).  Each result
    carries ``draw_stats`` (device media ``k_mean`` draws, the others the one
    batched draw), ``draws`` (n, per-medium mean and standard error, the median
    draw by ``draw_key`` and its seed) and ``scored_by`` per medium."""
    from types import SimpleNamespace as _NS

    live = [j for j, r in enumerate(results) if r is not None and r.tier > 0]
    if not live:
        return results
    dev = _device_eval([phenos[j] for j in live], [ctrls[j] for j in live], cfg,
                       spec=spec, seeds=[seeds[j] for j in live], shared=shared)
    out = list(results)
    for j, dd in zip(live, dev):
        stats = result_draw_stats(results[j])
        for m in DEVICE_MEDIA:
            if m in (results[j].segments or {}):
                stats[m] = dd.stats(m)
        pooled = pooled_result(results[j], stats)
        rows = dd.draws[:dd.k_mean]
        med = median_draw([_NS(segments={m: r[m] for m in DEVICE_MEDIA if m in r}, seed=r["seed"])
                           for r in rows])
        pooled.draws = {"n": int(dd.k_mean), "k_sampled": int(cfg.k_sampled),
                        "mean": {m: round(pooled_mean(stats[m]), 6) for m in stats},
                        "se": {m: round(pooled_se(stats[m]), 6) for m in stats},
                        "median_seed": int(med.seed)}
        pooled.scored_by = {m: ("device" if m in DEVICE_MEDIA else "batched")
                            for m in (results[j].segments or {})}
        pooled.notes = list(pooled.notes) + list(dd.notes)
        out[j] = pooled
    return out


def _place_on_median_draw(phenos, ctrls, results, cfg, n_draws, *, spec, seed,
                          shared, pool, log, cost):
    """Score each candidate at ``n_draws - 1`` more draws of its own and keep
    the median one (ROADMAP M3, 2026-10-08).

    C2 measured one draw's reliability at 0.18-0.30 on arch48's elites (draw
    variance 2.5-4.6x design variance), so a design placed on one draw is
    placed mostly on its luck.  The median of three is a real, reproducible
    result -- its ``eval_seed`` is the draw it came from, so a film reproduces
    it -- rather than an average no rollout produced.  Off at
    ``placement_draws = 1``; the cost is ``n_draws - 1`` more noise-free
    evaluations of the generation.
    """
    import time as _time

    k = len(phenos)
    base = list(seed) if isinstance(seed, (list, tuple)) else [int(seed)] * k
    extra = [placement_draw_seed(base[i], j) for j in range(1, n_draws) for i in range(k)]
    t0 = _time.perf_counter()
    with _phase(cost, "evaluate.placement_draws"):
        more = batchroll_eval(phenos * (n_draws - 1), ctrls * (n_draws - 1), cfg,
                              spec=spec, seed=extra, shared=shared, pool=pool)
    if cost is not None:
        cost.count("placement_draws", more)
    out, spread = [], []
    for i in range(k):
        mine = [results[i]] + [more[j * k + i] for j in range(n_draws - 1)]
        keys = [draw_key(r) for r in mine]
        spread.append(max(keys) - min(keys))
        out.append(median_draw(mine))
    if log is not None:
        log["placement_draws"] = int(n_draws)
        log["placement_wall"] = round(_time.perf_counter() - t0, 3)
        log["placement_spread"] = float(np.median(spread)) if spread else 0.0
    return out


def _copy_policy(policy, weights):
    """A policy with the same shape and different weights."""
    twin = Policy(n_obs=policy.n_obs, n_modes=policy.n_modes, hidden=policy.hidden,
                  gain=bool(getattr(policy, "gain", False)))
    twin.weights = np.asarray(weights, float)
    return twin


def batchroll_eval(phenos, ctrls, cfg, *, spec, seed, shared=None, pool=None):
    """One batched Tier-1 with given controllers and no axis identification.

    ``shared`` is passed through because the two policies' intents are *summed*
    at the point of use.  Refining a candidate's weights with the shared policy
    absent optimises one half of a sum against the other half being zero, and
    then stores the result to be scored with the other half present.

    ``pool`` spreads the batch over worker processes.  None, or a pool of one,
    is the single-process call this has always been.
    """
    return _batched(
        pool, phenos, spec=spec, controllers=ctrls,
        segment_seconds=cfg.segment_seconds, identify_axes=False, seed=seed,
        shared=shared, n_modes=cfg.n_modes)


def _batched(pool, phenos, **kwargs):
    """``evaluate_tier1_batch``, through the actor pool when there is one.

    One function so that every batched evaluation in the search -- the
    generation, the noise-free re-score, and each refinement step -- goes
    through the same door, and adding a second door is not how the two stop
    agreeing.
    """
    from ..envs import batchroll

    if pool is not None:
        return pool.evaluate_tier1(phenos, **kwargs)
    return batchroll.evaluate_tier1_batch(phenos, **kwargs)


#: The ``_meta`` keys a draw carries: everything that reads the evaluation
#: (``result``, ``ctrl``) or the scoring of it, so swapping them together
#: leaves the elite's record the experiment its score came from (the film reads
#: ``eval_seed``, ``gen``, the media, the basis and the policy; ROADMAP N11).
#: Left out: pheno-only keys (mass ... worst_check), ``features`` (a cell is
#: never re-filed), ``novelty`` and the scout's keys, ``island``, the
#: promotion and Tier-2 keys, and ``draws`` itself.
SCORED_KEYS = (
    "air", "water", "land", "mission_fraction", "energy_margin", "tier",
    "max_depth", "air_gates", "eval_seed", "gen", "scored_with_shared_policy",
    "mobility_rank", "mobility_cond", "mobility_underdetermined",
    "mobility_axes", "mobility_basis", "policy", "objectives", "score_parts",
    "stage", "stage_name", "rungs", "judged", "ladder_measurements",
    "critic_discount", "critic_features",
)


def _meta_light(pheno, result) -> dict:
    """The subset of ``_meta`` the critic reads, without the expensive parts."""
    seg = result.segments
    return {
        "mass": pheno.mass,
        "wing_loading": pheno.wing_loading,
        "aspect_ratio": pheno.aspect_ratio,
        "dof": pheno.n_actuated,
        "air": seg["air"].competence if "air" in seg else 0.0,
        "water": seg["water"].competence if "water" in seg else 0.0,
        "land": seg["land"].competence if "land" in seg else 0.0,
        "max_actuator_overload": max(
            (s.max_actuator_overload for s in seg.values()), default=0.0
        ),
    }


def _meta(pheno, result, ctrl) -> dict:
    seg = result.segments
    return {
        "mass": round(pheno.mass, 3),
        "span": round(pheno.max_span, 3),
        "wing_area": round(pheno.wing_area, 4),
        "aspect_ratio": round(pheno.aspect_ratio, 2),
        "wing_loading": round(pheno.wing_loading, 1),
        "density_ratio": round(pheno.density_ratio, 3),
        "battery_wh": round(pheno.genome.battery_wh, 1),
        "flap_hz": round(pheno.genome.flap_frequency, 2),
        "dof": pheno.n_actuated,
        # Rotor-carrying or not, per elite, so an archive snapshot can split
        # the population without re-building every genome (arch44 could not).
        "n_rotors": sum(1 for s in pheno.segments if getattr(s, "rotor", None) is not None),
        # The plan the graph descends from, set once at birth.  This used to
        # read ``lineage[0]``, which is the oldest surviving *mutation operator*
        # name in a 24-entry rolling window, so the field mixed plan names with
        # operator names and could not be used for a diversity claim.
        "body_plan": (getattr(pheno.genome, "body_plan", "") or "?"),
        "feasible": bool(pheno.report.ok),
        # Which flight gates this design fails, so the wingless class is
        # countable in the record rather than inferred from wing_area later.
        "air_gates": list(getattr(result, "air_gates", []) or []),
        "margin": round(pheno.report.min_margin, 3),
        "worst_check": pheno.report.worst.name if pheno.report.worst else "",
        "mission_fraction": round(result.mission_fraction, 4),
        "energy_margin": round(result.energy_margin, 3),
        "tier": result.tier,
        "air": round(seg["air"].competence, 3) if "air" in seg else 0.0,
        "water": round(seg["water"].competence, 3) if "water" in seg else 0.0,
        "land": round(seg["land"].competence, 3) if "land" in seg else 0.0,
        "max_depth": round(max((s.max_depth for s in seg.values()), default=0.0), 2),
        # `control_rank`, not `rank`: the number of axes worth commanding,
        # which is a judgement with a threshold behind it.  The conditioning
        # rides along so a telemetry reader can tell a well-identified basis
        # from one the damped inverse is carrying.
        "mobility_rank": {k: v.control_rank for k, v in result.mobility.items()},
        "mobility_cond": {k: v.condition for k, v in result.mobility.items()},
        "mobility_underdetermined": {
            k: v.underdetermined for k, v in result.mobility.items()},
        "mobility_axes": {k: v.describe() for k, v in result.mobility.items()},
        # The basis itself, not just its rank and its description.
        #
        # `_refined_controller_for` justifies leaving this out as "a matrix per
        # domain, too large to keep on every cell".  Measured, the matrices are
        # (6, 22) to (6, 64) -- about 350 floats per elite across both domains,
        # so roughly 650 kB for an archive of 230.  The stated reason is
        # contradicted by the size, and the cost of not keeping it is that every
        # consumer re-runs an identification: the showcase, Tier-2 verification,
        # and any offline re-measurement.  Worse, identification is seeded, and
        # the seed was not kept either, so what came back was not necessarily
        # what the score was earned against.
        #
        # Read from the *controller* first and from the result second.  The
        # number that gets archived comes from the noise-free re-score, which
        # runs with `identify_axes=False`, so `result.mobility` is empty for most
        # elites -- which is why arch38's archive has `mobility_axes: {}` on the
        # design it filmed.  `ctrl.bases` is where the identifying pass left it,
        # and it is the basis the score was actually earned against.
        "mobility_basis": {
            k: {"modes": np.asarray(v.modes, float).tolist(),
                "effects": np.asarray(v.effects, float).tolist(),
                "authority": np.asarray(v.authority, float).tolist(),
                "medium": str(v.medium)}
            for k, v in (
                ((ctrl.bases if ctrl is not None and ctrl.bases else None)
                 or result.mobility or {}).items())
            if v is not None
        },
        "policy": (ctrl.policy.weights.tolist()
                   if ctrl is not None and ctrl.policy is not None else None),
        # What it takes to reproduce this number, which the archive did not
        # record and therefore could not do.
        #
        # The genome, the elite's own policy weights and the shared network's
        # snapshots were all kept, so the *machine* survived a run.  The
        # *experiment* did not: the per-candidate evaluation seed is drawn from
        # the run's RNG stream (`int(rng.integers(1 << 30))`) and was never
        # written down, and `scatter` draws the whole initial condition from it.
        # Measured on arch38's mission-best: `max_depth` re-measured 9.51-9.69 m
        # against an archived 9.60 -- robust to the initial condition -- while
        # `takeoff_height` re-measured 0.000 m against an archived 2.288, and
        # nothing on disk said which draw produced the second number.
        #
        # `gen` is here for the shared half: the policy this score was earned
        # with is the network as it stood at that generation, and the snapshots
        # are periodic, so without the generation you cannot even pick the right
        # one.
        "eval_seed": (int(getattr(result, "eval_seed", -1))
                      if getattr(result, "eval_seed", None) is not None else None),
    }


def _score_candidate(state: SearchState, pheno, result, parent, *,
                     commit: bool = True, at_cell=None) -> dict:
    """Everything that decides a finished candidate's fitness, and where it goes.

    ``_place`` calls this with ``commit=True``, which feeds the descriptors, the
    judge, the curriculum's stage seed and its blend window as it always did.
    ``commit=False`` touches none of them, so a candidate can be scored against
    the archive as it stands without changing anything -- the dry run AK needs
    to ask whether refinement changed where a design lands.  The only difference
    between the two is that the dry run's population standings do not yet
    include the candidate itself.
    """
    feats = episode_features(result, pheno)
    if commit and state.descriptors is not None:
        state.descriptors.observe(feats)
    # The hand-picked descriptor stays in use until the projection has actually
    # been fitted.  An unfitted projector returns the first four raw features,
    # which are time fractions and a speed -- nothing like the ranges the
    # archive was built with -- so switching before the fit would file every
    # early design into a corner of the grid for no reason.
    if state.descriptors is not None and state.descriptors.fitted:
        bd = state.descriptors.project(feats)
    else:
        bd = behaviour_descriptor(pheno, result)
    # --- scoring -----------------------------------------------------------
    #
    # Four things now decide what a design is worth, and each does one job.
    #
    #   the judge     turns raw measurements into a rung on a fixed ladder plus
    #                 a fraction of a bar that ratchets, so the standard rises
    #                 with the population without the record becoming unreadable
    #   the island    decides which domains count at all, so a specialist is not
    #                 scored on media it has deliberately given up
    #   the critic    discounts designs whose cheap score it predicts will not
    #                 survive expensive checking; it can only ever subtract
    #   the curriculum decides which question this cell is ready to be asked,
    #                 and supplies a gradient where the mission has none
    judged = {}
    for dom, seg in result.segments.items():
        js = state.judge.score(dom, getattr(seg, "measurements", {}) or {})
        judged[dom] = js
    tset = getattr(result, "transitions", None) or TransitionSet()
    tmeas = tset.component_means()
    tmeas["crossed_fraction"] = tset.crossed_fraction
    judged["transition"] = state.judge.score("transition", tmeas)
    if commit:
        state.judge.observe({
            **{d: (getattr(s, "measurements", {}) or {}) for d, s in result.segments.items()},
            "transition": tmeas,
        })

    cell = state.archive.cell_of(bd) if at_cell is None else tuple(at_cell)
    # An unvisited cell starts at the stage its parent had earned, not at zero.
    # 58.9% of arch31's children landed in an empty cell and every one of them
    # was asked the easiest question regardless of what its lineage could
    # already do, which is why 69.1% of all evaluations sat at stage 0 and the
    # handover ramp never left the floor.  See Curriculum.seed_stage.
    inherited_stage = state.curriculum.stage_of(parent.cell) if parent is not None else 0
    if commit:
        stage = state.curriculum.seed_stage(cell, inherited_stage)
    else:
        stage = state.curriculum.stage_for(cell, inherited_stage)
    base = island_score(state.island, result, tset)
    sr = state.curriculum.evaluate(cell, result, tset, stage=stage)
    # A cell that has been promoted is asked a harder question, and the answer
    # to that question is what it is scored on.  Below the top stage the
    # curriculum's projection replaces the island's, because the island's
    # objective is the *final* question and asking it of a design three stages
    # away is the sparse-reward trap this exists to avoid.
    # How much of the blend the island's own objective has earned, rather than a
    # flat half.  See Curriculum.handover: the islands are an early device and
    # the search is looking for a triphibian again by the end, so the weight has
    # to move.  A fixed 0.5 left the air island selecting 96% on a score that
    # does not read air.
    # A design competent in none of its island's media stands at 0 on every
    # half and is flagged for the archive (ROADMAP N5; ARCH51_SPEC L5).  Asked
    # before the window is fed: the window ranks only the designs above it.
    floored = below_competence_floor(state.island, result)
    if commit:
        state.curriculum.observe_blend(base, sr.score, sr.stage,
                                       float(result.mission_fraction),
                                       at_floor=bool(floored))
    # Blend the two halves as population standings, not raw scores.  They are
    # not on the same scale -- measured over arch30 the island half spans 0.0437
    # p10-p90 and the curriculum half 0.5092 -- so a convex combination of the
    # raw values hands the decision to whichever half happens to be larger,
    # whatever weight is nominally applied.  See Curriculum.standing.
    isl_q, cur_q = state.curriculum.standing(base, sr.score, sr.stage)
    mis_q = state.curriculum.mission_standing(result.mission_fraction, sr.stage)
    w = state.curriculum.handover(sr.stage)
    if floored:
        isl_q, cur_q, mis_q = 0.0, 0.0, 0.0
    # Three quantiles, not two.  The first two answer "how well did this design
    # answer the question its cell was asked"; the third answers "how much of
    # the mission did it actually do", and measurement says those are nearly
    # unrelated -- corr(archive fitness, mission_fraction) = 0.159 over arch31's
    # 9384 evaluations, with corr against the weakest competence at 0.003 and
    # against the energy margin at 0.056, both of which are factors of the
    # mission the score could not see.  See Curriculum.mission_standing.
    mw = float(np.clip(getattr(state.config, "mission_weight", 0.30), 0.0, 1.0))
    base = float((1.0 - mw) * (w * isl_q + (1.0 - w) * cur_q) + mw * mis_q)
    at_floor = bool(floored or base <= ZERO_SCORE)
    frank = floor_rank(state.island, result) if getattr(state.config, "floor_tiebreak", False) else 0.0
    cfeat = critic_features(_meta_light(pheno, result), result)
    discount = state.critic.discount(cfeat) if state.critic is not None else 1.0
    fit = float(base * discount)
    obj = objectives(pheno, result)
    # The island's own objective replaces the generic mission fraction in the
    # dominance vector, so an island's Pareto front is a front over *its* task.
    obj[0] = float(base if result.feasible else -0.5 + 0.5 * base)

    return {"feats": feats, "bd": bd, "judged": judged, "tset": tset, "tmeas": tmeas, "cell": cell, "sr": sr, "isl_q": isl_q, "cur_q": cur_q, "mis_q": mis_q, "w": w, "mw": mw, "base": base, "at_floor": at_floor, "frank": frank, "cfeat": cfeat, "discount": discount, "fit": fit, "obj": obj}


def _place(state: SearchState, genome, pheno, result, ctrl, parent, operators) -> str:
    """Score a finished candidate, file it, and credit everyone involved."""
    cfg = state.config
    if result.tier == 0:
        state.tier0_rejected += 1
        state.telemetry.event(
            {"kind": "tier0_reject", "gen": state.archive.generation,
             "margin": round(pheno.report.min_margin, 3),
             "worst": pheno.report.worst.name if pheno.report.worst else "",
             "operators": operators}
        )
        state.curator.credit(operators, "rejected", 0.0)
        state.curator.note_offspring(parent, "rejected")
        return "rejected"

    sc = _score_candidate(state, pheno, result, parent, commit=True)
    feats, bd, judged, tset, tmeas, cell, sr = (
        sc[k] for k in ("feats", "bd", "judged", "tset", "tmeas", "cell", "sr"))
    isl_q, cur_q, mis_q, w, mw, base = (
        sc[k] for k in ("isl_q", "cur_q", "mis_q", "w", "mw", "base"))
    cfeat, discount, fit, obj = (sc[k] for k in ("cfeat", "discount", "fit", "obj"))

    if result.exploit:
        state.curator.quarantine(bd, result.exploit, genome)
        state.telemetry.exploit(
            {"gen": state.archive.generation, "reason": result.exploit,
             "descriptor": bd,
             "meta": {**_meta(pheno, result, ctrl),
                      "gen": int(state.archive.generation)}}
        )
        state.curator.credit(operators, "rejected", 0.0)
        state.curator.note_offspring(parent, "rejected")
        return "exploit"

    previous = state.archive.cells[cell].fitness if cell in state.archive.cells else 0.0
    meta = _meta(pheno, result, ctrl)
    meta["gen"] = int(state.archive.generation)
    # What drove the scored rollout, so it can be driven again: whether the
    # shared policy was summed in, and -- by `gen` -- which network it was
    # (`scoring_networks/gen{gen}.npz`).  Before 2026-09-21 the actor pool
    # silently dropped the shared policy from these rollouts on any generation
    # split into more than one shard; a record without this key may have been
    # scored either way.
    meta["scored_with_shared_policy"] = bool(state.shared is not None)
    # The raw feature vector travels with the elite.  A learned projection moves,
    # and re-binning has to re-project from the features rather than from a
    # latent coordinate that no longer means the same thing.
    meta["features"] = [float(x) for x in feats]
    meta["objectives"] = {n: round(float(v), 4) for n, v in zip(OBJECTIVE_NAMES, obj)}
    meta["island"] = state.island
    meta["stage"] = sr.stage
    meta["stage_name"] = (state.curriculum.stage_name(sr.stage)
                          if hasattr(state.curriculum, "stage_name")
                          else STAGES[sr.stage][0])
    meta["rungs"] = {d: j["rung"] for d, j in judged.items()}
    meta["judged"] = {d: round(j["total"], 3) for d, j in judged.items()}
    # The raw numbers the judge's bars are quantiles *of*.  Kept so that if this
    # design is later invalidated, the auditor can ask whether it is one of the
    # designs that moved a bar, instead of rolling every bar back on the mere
    # fact that some design somewhere failed an audit.
    meta["ladder_measurements"] = {
        **{d: dict(getattr(s, "measurements", {}) or {}) for d, s in result.segments.items()},
        "transition": dict(tmeas),
    }
    meta["critic_discount"] = round(discount, 3)
    meta["critic_features"] = [float(x) for x in cfeat]
    # Every term of the scalar that decided this design's fate, so that a run
    # can be decomposed afterwards instead of re-derived from the code.
    meta["score_parts"] = {
        "island_q": round(isl_q, 4), "curriculum_q": round(cur_q, 4),
        "mission_q": round(mis_q, 4), "handover": round(w, 4),
        "mission_weight": round(mw, 4), "blend": round(base, 4),
        "at_floor": bool(sc["at_floor"]),
    }

    # What was knowable about this design at birth, for the scout.  Novelty is
    # computed against the archive *before* the design is filed, otherwise every
    # design is zero distance from itself.
    if state.scout is not None:
        meta["novelty"] = round(novelty_of(bd, state.archive), 4)
        meta["fitness"] = fit
        meta["n_parts"] = len(genome.parts)
        meta["cppn_complexity"] = sum(len(c.connections) for c in genome.cppns)
        meta["distance_to_next_rung"] = round(
            1.0 - float(np.mean([j["within"] for j in judged.values()])), 4
        )
        sfeat = scout_features(
            meta,
            novelty=meta["novelty"],
            parent_fitness=float(parent.fitness) if parent is not None else None,
            mobility=result.mobility,
        )
        meta["scout_features"] = [float(x) for x in sfeat]

    device = getattr(cfg, "evaluator", "batched") == "device"
    if device:
        # A6: the candidate enters with its draws' statistics; its competences
        # (and so ``fit`` and ``obj[0]``) are already their pooled means.
        meta["draw_stats"] = result_draw_stats(result)
        meta["device_draws"] = dict(getattr(result, "draws", None) or {})
        meta["scored_by"] = dict(getattr(result, "scored_by", None) or {})
    if int(getattr(cfg, "reeval_per_generation", 0)) > 0 and not device:
        meta["draws"] = [{"base": base, "fit": fit, "obj": [float(x) for x in obj],
                          "at_floor": bool(sc["at_floor"]),
                          "meta": {k: meta[k] for k in SCORED_KEYS if k in meta}}]

    status = state.archive.add(genome, fit, bd, meta, tier=result.tier, objectives=obj,
                               at_floor=sc["at_floor"], floor_rank=sc["frank"])
    state.curriculum.update(cell, sr)

    if state.scout is not None:
        state.scout.record(
            design_id=f"{state.island}:{genome.genome_id}",
            parent_id=(f"{state.island}:{parent.genome.genome_id}"
                       if parent is not None and getattr(parent.genome, "genome_id", None)
                       else None),
            generation=state.archive.generation,
            fitness=fit, island=state.island, features=sfeat,
        )

    state.curator.observe_domains(meta)
    # What the operator has to beat: whatever already held the cell *and* the
    # parent it was applied to.  ``previous`` alone is zero for an unoccupied
    # cell, which made "landed somewhere empty" indistinguishable from a real
    # improvement -- see Curator.credit.
    reference = max(previous, float(parent.fitness) if parent is not None else 0.0)
    state.curator.credit(operators, status, fit - reference)
    state.curator.note_offspring(parent, status)
    state.telemetry.event(
        {"kind": "evaluate", "gen": state.archive.generation, "status": status,
         "fitness": round(fit, 4), "cell": list(cell), "operators": operators,
         "wall": round(result.wall_time, 2), "notes": result.notes[:8],
         **{k: v for k, v in meta.items()
            if k not in ("policy", "features", "critic_features", "scout_features")}}
    )
    return status


def _reevaluate(state, elite, pheno, result, ctrl) -> str:
    """One more draw of an archived representative (ROADMAP N11).  Feeds no window."""
    gen = int(state.archive.generation)
    cell = list(elite.cell)
    if result.tier == 0 or not any(m is elite for m in state.archive.fronts.get(elite.cell) or []):
        state.telemetry.event({"kind": "reevaluate", "gen": gen, "island": state.island,
                               "cell": cell, "status": "orphan"})
        return "orphan"
    if result.exploit:
        state.curator.quarantine(elite.descriptor, result.exploit, elite.genome)
        state.telemetry.event({"kind": "reevaluate", "gen": gen, "island": state.island,
                               "cell": cell, "status": "exploit", "reason": result.exploit})
        return "exploit"
    sc = _score_candidate(state, pheno, result, elite, commit=False, at_cell=elite.cell)
    meta = _rescored_meta(state, elite, pheno, result, ctrl, sc, gen)
    draw = {"base": sc["base"], "fit": sc["fit"], "obj": [float(x) for x in sc["obj"]],
            "at_floor": bool(sc["at_floor"]), "meta": {k: meta[k] for k in SCORED_KEYS if k in meta}}
    # The buffer's first entry is the elite's own draw.  ``record_draw`` would
    # synthesise it with an empty ``meta``, and if it later became the median its
    # eval_seed, gen, media and policy would not come back; so seed it here with
    # the scored keys the elite carries now (an archive restored from before N11,
    # or a seed elite, has no buffer yet).
    if not elite.meta.get("draws"):
        elite.meta["draws"] = [{
            "base": float((elite.meta.get("score_parts") or {}).get("blend", elite.fitness)),
            "fit": float(elite.fitness),
            "obj": [float(x) for x in elite.objectives],
            "at_floor": bool(elite.at_floor),
            "meta": {k: elite.meta[k] for k in SCORED_KEYS if k in elite.meta}}]
    first = (elite.meta["draws"][0].get("meta") or {}).get("eval_seed", elite.meta.get("eval_seed"))
    before = float(elite.fitness)
    out = state.archive.record_draw(elite, draw)
    state.telemetry.event({"kind": "reevaluate", "gen": gen, "island": state.island,
                           "cell": cell, "status": "recorded", "draws": out["n"],
                           "fitness_before": round(before, 4),
                           "fitness_after": round(float(elite.fitness), 4),
                           "eval_seed": meta.get("eval_seed"), "first_eval_seed": first,
                           "median_eval_seed": elite.meta.get("eval_seed"),
                           "removed": len(out["removed"]),
                           **{m: meta.get(m) for m in ("air", "water", "land")}})
    return "recorded"


def _rescored_meta(state, elite, pheno, result, ctrl, sc, gen) -> dict:
    """The scored keys of a re-evaluation of ``elite``: ``_meta`` plus what
    ``_place`` writes beyond it, from the scoring ``sc``."""
    meta = _meta(pheno, result, ctrl)
    # A draw at the stored basis identified nothing, so ``result.mobility`` is
    # empty; keep the elite's own identification record (IMPL_1010 P1, F11).
    if not result.mobility:
        for key in ("mobility_rank", "mobility_cond", "mobility_underdetermined", "mobility_axes"):
            if key in elite.meta:
                meta[key] = elite.meta[key]
    # The keys ``_place`` writes beyond ``_meta``, for the scored subset.
    meta["gen"] = gen
    meta["scored_with_shared_policy"] = bool(state.shared is not None)
    meta["objectives"] = {n: round(float(v), 4) for n, v in zip(OBJECTIVE_NAMES, sc["obj"])}
    meta["stage"] = sc["sr"].stage
    meta["stage_name"] = (state.curriculum.stage_name(sc["sr"].stage)
                          if hasattr(state.curriculum, "stage_name")
                          else STAGES[sc["sr"].stage][0])
    meta["rungs"] = {d: j["rung"] for d, j in sc["judged"].items()}
    meta["judged"] = {d: round(j["total"], 3) for d, j in sc["judged"].items()}
    meta["ladder_measurements"] = {
        **{d: dict(getattr(s, "measurements", {}) or {}) for d, s in result.segments.items()},
        "transition": dict(sc["tmeas"]),
    }
    meta["critic_discount"] = round(sc["discount"], 3)
    meta["critic_features"] = [float(x) for x in sc["cfeat"]]
    meta["score_parts"] = {
        "island_q": round(sc["isl_q"], 4), "curriculum_q": round(sc["cur_q"], 4),
        "mission_q": round(sc["mis_q"], 4), "handover": round(sc["w"], 4),
        "mission_weight": round(sc["mw"], 4), "blend": round(sc["base"], 4),
        "at_floor": bool(sc["at_floor"]),
    }
    return meta


def _reevaluate_pooled(state, elite, pheno, result, ctrl) -> str:
    """A re-evaluation under ``evaluator == "device"`` (IMPL_1010 A6, N11's
    meaning on that path): ``result`` carries ``k_mean`` fresh draws at the
    stored basis; they are added to the elite's ``draw_stats``, and the elite is
    re-scored on the new pooled mean and re-settled in its cell by dominance, so
    an incumbent whose first draws were lucky loses its place once its pooled
    mean falls.  Feeds no window."""
    gen = int(state.archive.generation)
    cell = list(elite.cell)
    if result.tier == 0 or not any(m is elite for m in state.archive.fronts.get(elite.cell) or []):
        state.telemetry.event({"kind": "reevaluate", "gen": gen, "island": state.island,
                               "cell": cell, "status": "orphan"})
        return "orphan"
    if result.exploit:
        state.curator.quarantine(elite.descriptor, result.exploit, elite.genome)
        state.telemetry.event({"kind": "reevaluate", "gen": gen, "island": state.island,
                               "cell": cell, "status": "exploit", "reason": result.exploit})
        return "exploit"
    held = elite.meta.get("draw_stats") or {
        m: draw_stats([float(elite.meta[m])]) for m in ("air", "water", "land")
        if elite.meta.get(m) is not None}
    fresh = result_draw_stats(result)
    merged = add_draw_stats(held, fresh)
    pooled = pooled_result(result, merged)
    sc = _score_candidate(state, pheno, pooled, elite, at_cell=elite.cell, commit=False)
    meta = _rescored_meta(state, elite, pheno, pooled, ctrl, sc, gen)
    # The elite's record of where it came from stays: its birth draw's seed and
    # generation (land and the crossings are reproduced at that seed).
    for key in ("eval_seed", "gen"):
        meta.pop(key, None)
    meta["draw_stats"] = merged
    meta["device_draws"] = dict(getattr(result, "draws", None) or {})
    meta["scored_by"] = dict(getattr(result, "scored_by", None) or {})
    before = float(elite.fitness)
    removed = state.archive.rescore(elite, sc["fit"], sc["obj"], sc["at_floor"], meta)
    state.telemetry.event({"kind": "reevaluate", "gen": gen, "island": state.island,
                           "cell": cell, "status": "recorded",
                           "draws": {m: int(s["n"]) for m, s in merged.items()},
                           "fitness_before": round(before, 4),
                           "fitness_after": round(float(elite.fitness), 4),
                           "eval_seed": getattr(result, "eval_seed", None),
                           "removed": len(removed),
                           **{m: meta.get(m) for m in ("air", "water", "land")}})
    return "recorded"


# --------------------------------------------------------------------------


def _dry_status(state: SearchState, pheno, result, parent) -> str:
    """The status ``_place`` would give ``result`` now, changing nothing."""
    if result.tier == 0:
        return "rejected"
    if result.exploit:
        return "exploit"
    sc = _score_candidate(state, pheno, result, parent, commit=False)
    return state.archive.would_add(sc["fit"], sc["bd"], sc["obj"], at_floor=sc["at_floor"],
                                   floor_rank=sc["frank"])


def _funnel(state: SearchState, parents):
    """AK's refinement funnel for this generation, or ``None`` for everyone."""
    margin = getattr(state.config, "controller_refine_funnel", None)
    if margin is None:
        return None
    margin = float(margin)

    def near(j, pheno, result) -> bool:
        if result is None or result.tier == 0 or result.exploit:
            return False
        sc = _score_candidate(state, pheno, result, parents[j], commit=False)
        inc = state.archive.cells.get(sc["cell"])
        return inc is None or sc["fit"] >= (1.0 - margin) * float(inc.fitness)
    return near


def _check_learner(cfg: SearchConfig) -> None:
    """Refuse a learner configuration that would silently not do what it says."""
    from ..learning.grpo import LEARNERS
    if cfg.shared_learner not in LEARNERS:
        raise ValueError(f"shared_learner={cfg.shared_learner!r}; expected one "
                         f"of {LEARNERS}")
    if cfg.shared_learner == "ppo":
        return
    if not cfg.use_shared_policy:
        raise ValueError(f"shared_learner={cfg.shared_learner!r} trains the "
                         "shared policy, which is off: add --shared-policy")
    if cfg.grpo_group < 2:
        raise ValueError(f"grpo_group={cfg.grpo_group}: a group of one has no "
                         "mean to be relative to")
    if cfg.grpo_bodies < 1:
        raise ValueError(f"grpo_bodies={cfg.grpo_bodies}: need at least one")


#: Exploration streams of the GRPO rollouts start here, clear of the
#: generation's own (a machine's place in the batch, so below ``batch``).
GRPO_STREAM_BASE = 1 << 20


def air_pair_measurable(result) -> bool:
    """True when this evaluation's air pair was measurable: aloft and served
    through the turn command in both mirrored halves (``pair_turn_factor`` > 0.5)."""
    seg = (getattr(result, "segments", {}) or {}).get("air")
    if seg is None or getattr(seg, "failure", ""):
        return False
    m = getattr(seg, "measurements", None) or {}
    return (m.get("pair_turn_factor") or 0.0) > 0.5 and m.get("pair_turn_mean") is not None


def _grpo_rollouts(state: SearchState, cfg: SearchConfig, gen: int, evaluated,
                   stage_log: dict, spec):
    """The learning-only rollouts: ``grpo_group`` repeats of a few bodies.

    Returns ``(GroupRolloutBuffer or None, record)``.  **Nothing here is
    scored, placed or kept**: the results of the batched call are dropped, the
    controllers handed to it are copies, and the function touches neither the
    archive nor the curator nor ``state.evaluated``.  That is the property
    ``test_search`` holds it to.

    The bodies are drawn from a stream derived from ``(seed, gen)`` alone, so
    nothing the run's own streams produce moves when this is on, and a resume
    redraws the same ones.  Each faces the evaluation seed its body was scored
    on, hence its scatter and task; only the exploration noise differs between the
    members of a group (``streams``).  Controllers are the ones the bodies were
    archived with, with their measured axes, so no identification is repeated.
    """
    import time as _time

    from ..envs.evaluate import Controller
    from ..learning.grpo import GroupRolloutBuffer

    eligible = [j for j, got in enumerate(evaluated)
                if got is not None and got[2] is not None]
    seed = stage_log.get("seed")
    own = stage_log.get("seeds") or {}
    if not eligible or seed is None:
        return None, {"skipped": True,
                       "reason": "no body passed Tier-0 through the batched path"}
    draw = np.random.default_rng([int(cfg.seed) & 0x7FFFFFFF, int(gen), 0x6752])
    n_b = min(int(cfg.grpo_bodies), len(eligible))
    first = []
    if getattr(cfg, "grpo_measurable_first", False):
        first = [j for j in eligible if air_pair_measurable(evaluated[j][1])]
    take = min(len(first), n_b)
    chosen = [int(j) for j in (draw.choice(first, size=take, replace=False) if take else [])]
    rest = [j for j in eligible if j not in set(chosen)]
    if n_b - take > 0:
        chosen += [int(j) for j in draw.choice(rest, size=n_b - take, replace=False)]
    chosen = sorted(chosen)

    G = int(cfg.grpo_group)
    phenos, ctrls, groups, streams, draws = [], [], [], [], []
    for b, j in enumerate(chosen):
        pheno, _result, ctrl = evaluated[j]
        for g in range(G):
            phenos.append(pheno)
            draws.append(int(own.get(j, seed)))
            pol = (None if ctrl.policy is None
                   else _copy_policy(ctrl.policy, ctrl.policy.weights))
            ctrls.append(Controller(params=ctrl.params, policy=pol,
                                    bases=ctrl.bases))
            groups.append(b)
            streams.append(GRPO_STREAM_BASE + b * G + g)

    gbuf = GroupRolloutBuffer(air_turn_reward=getattr(cfg, "air_turn_reward", 0.0))
    pool = state.pool
    n_calls = len(pool.shard_log) if pool is not None else 0
    t0 = _time.perf_counter()
    results = _batched(
        pool, phenos, spec=spec, shared=state.shared, buffer=gbuf,
        n_modes=cfg.n_modes, controllers=ctrls,
        segment_seconds=cfg.segment_seconds, identify_axes=False,
        seed=draws, streams=streams, groups=groups)
    wall = round(_time.perf_counter() - t0, 3)
    del results                      # learning-only: no score leaves this function
    calls = []
    if pool is not None:
        calls = list(pool.shard_log[n_calls:])
        del pool.shard_log[n_calls:]
    return gbuf, {"wall": wall, "bodies": n_b, "group": G,
                  "rollouts": len(phenos), "chosen": chosen,
                  "shards": [c["walls"] for c in calls]}


def _stage_event(state: SearchState, gen: int, log: dict, *, refined: int,
                 changed: int, placed: int) -> None:
    """One ``stages`` event per generation: where its wall went (AK, AJ).

    ``main``, ``rescore`` and each refinement step's wall; trials accepted per
    step; how many placed designs a step changed (``refined``) and how many of
    those it moved to another placement status (``placement_changed``, AK's
    pre-registered read: under 5% of ``placed`` and at most one step stays);
    and each sharded call's per-shard walls, from which ``idle`` -- the share
    of worker time spent waiting on the slowest shard -- is computed (AJ: under
    ~10% closes it).
    """
    calls = list(state.pool.shard_log) if state.pool is not None else []
    if state.pool is not None:
        state.pool.shard_log.clear()
    waited = worked = 0.0
    for c in calls:
        top = max(c["walls"], default=0.0)
        waited += sum(top - w for w in c["walls"])
        worked += top * len(c["walls"])
    state.telemetry.event({
        "kind": "stages", "gen": gen, "island": state.island,
        "main": log.get("main_wall"), "rescore": log.get("rescore_wall"),
        "refine_steps": log.get("step_walls", []),
        # True when step one was scored inside the re-score's batch
        # (MERGE_FIRST_REFINE): ``rescore`` then holds step one's wall and
        # ``refine_steps[0]`` is 0.0.
        "merged_step_one": bool(log.get("merged_step_one")),
        "accepted": log.get("accepted", []),
        "funnel": log.get("funnel"),
        # Distinct task draws the generation's candidates faced: 1 when the
        # draw is shared, the number scored when each has its own (M2).
        "draws": len(set((log.get("seeds") or {}).values())) or None,
        "placement_draws": log.get("placement_draws"),
        "placement_spread": log.get("placement_spread"),
        "placed": placed, "refined": refined, "placement_changed": changed,
        "shards": [c["walls"] for c in calls],
        "idle": round(waited / worked, 4) if worked > 0 else None,
        # Present only when GRPO ran, so an off run's event is what it was.
        **({"grpo": log["grpo"]} if log.get("grpo") else {}),
    })


def shared_policy_for(cfg: SearchConfig):
    """The shared policy a run starts from: a body twist (plus the gait gain
    when on) at ``cfg.shared_hidden`` and ``cfg.shared_log_std``."""
    from ..learning import ppo as _ppo
    return _ppo.SharedPolicy(
        TriphibianEnv.OBS_DIM, TWIST_DIM + (1 if cfg.gait_gain else 0),
        hidden=cfg.shared_hidden, log_std=cfg.shared_log_std)


def _device_usable(devroll) -> tuple:
    """``devroll.usable()`` plus the batched kernel, which still scores land and
    the crossings under ``evaluator == "device"``."""
    from ..envs import batchroll as _br
    ok, why = devroll.usable()
    if ok and not _br.AVAILABLE:
        return False, f"the batched pass is on the CPU: {_br.UNAVAILABLE_REASON}"
    return ok, why


def run_search(cfg: SearchConfig, spec: MissionSpec | None = None,
               on_generation=None, should_stop=None) -> SearchState:
    """Run the whole loop.  Returns the final state, checkpointed as it goes.

    ``should_stop`` is an optional callable taking ``(generation, report)`` and
    returning something truthy to stop.  It is polled once per generation,
    immediately after the periodic checkpoint block, and a stop forces a
    checkpoint before breaking -- so honouring one costs at most the generation
    in flight and never the generations since the last periodic write.  Leaving
    it None is exactly the behaviour every run before it existed had.

    It is the seam the job layer drives a pause or a cancel through
    (``adapters/trainers/search.py``).  Polled per generation rather than per
    evaluation because a generation boundary is where the archives, the shared
    policy and the RNG stream are all consistent; stopping anywhere else would
    mean a checkpoint that cannot be resumed from.

    The shape of one generation:

      1. pick an island and breed a batch there, scored on that island's terms,
         at the difficulty stage its cell has earned, discounted by the critic
      2. every ``tier2_every`` generations, verify the best of the current
         island against the full mission -- and label the critic with what that
         verification found, which is the only way it learns anything
      3. every ``audit_every``, audit the designs the critic is most suspicious
         of; invalidate what fails and veto any bar the judge raised on the
         strength of it
      4. every ``judge_update_every``, let the bar ratchet
      5. every ``migrate_every``, move designs between islands and cross
         specialists from different ones
    """
    spec = spec or MissionSpec()
    _check_learner(cfg)

    # Decide once, here, whether the GPU path can actually run -- not merely
    # whether it imports.  ``batchroll.AVAILABLE`` is an import-time answer and
    # a driver version mismatch does not surface until the pipeline is
    # constructed, so a run could pass every guard, build its archive and die at
    # the first batch hours later.  ``usable()`` probes construction in a
    # subprocess.  A failure takes the CPU path only on a machine with no GPU
    # (``envs.device``); with a GPU present it raises ``GpuUnusable`` here, at
    # t=0, with the reason.  The CPU path downgrades AVAILABLE so the
    # per-generation guard below takes it and says so.
    from ..envs import batchroll as _br
    from ..envs import device as _device

    _backend, _why = _device.choose(_br.usable)
    if _backend == "cpu":
        _br.AVAILABLE = False
        _br.UNAVAILABLE_REASON = _why
    # IMPL_1010 A6: the device path is asked for by name; refuse at t=0 rather
    # than fall back to the batched path and score a different quantity.
    if cfg.evaluator == "device":
        from ..envs import devroll as _devroll
        _dok, _dwhy = _device_usable(_devroll)
        if not _dok:
            raise RuntimeError(f"evaluator='device' but the device path is not usable: {_dwhy}")

    # Pin the commit the checkpoints will name to the one this process started
    # from; see ``ops.checkpoint._git_sha``.
    try:
        from ..ops import checkpoint as _ckpt
        _ckpt._git_sha()
    except Exception:                                             # noqa: BLE001
        pass

    rng = np.random.default_rng(cfg.seed)
    telemetry = Telemetry(cfg.run_dir, event_sample=cfg.event_sample)

    # Worker processes, created once and kept: a worker pays for importing
    # MuJoCo and torch and for allocating its own GPU pipeline, and that is a
    # per-worker cost rather than a per-generation one.
    from ..envs.actors import ActorPool

    # Before the pool: its worker processes build their own environments and
    # read this from the environment they inherit.
    os.environ["DYTISCIDAE_ACTION_RATE_PENALTY"] = str(float(cfg.action_rate_penalty))
    pool = ActorPool(cfg.workers, min_shard=cfg.min_shard,
                     per_worker=cfg.pool_per_worker, balance=cfg.pool_balance)

    archipelago = Archipelago(migrate_every=cfg.migrate_every, n_migrants=cfg.n_migrants)
    curricula: dict = {}
    # The hand-picked axes are only the bootstrap grid -- the learned ones
    # replace them at the first refit -- but their resolution has to match the
    # budget from the first generation, not from the first refit.
    boot_axes = [(n, lo, hi, min(b, int(cfg.descriptor_bins)))
                 for (n, lo, hi, b) in BD_AXES]
    for name in cfg.islands:
        a = Archive(boot_axes)
        cur = Curator(a, seed=cfg.seed, extra_operators=(
            ("wing_compliance",) if getattr(cfg, "wing_compliance", False) else ()))
        archipelago.register(name, a, cur)
        curricula[name] = curriculum_for(name)
        # So that pruning or quarantining a cell also drops its stage: the
        # curriculum is keyed by cell and nothing else was telling it when a
        # cell stopped existing.
        cur.curriculum = curricula[name]

    state = SearchState(
        telemetry=telemetry, config=cfg, rng=rng,
        archipelago=archipelago, curricula=curricula,
        judge=Judge(quantile=cfg.judge_quantile, update_every=cfg.judge_update_every),
        auditor=Auditor(),
        critic=Critic(refit_every=cfg.critic_refit_every) if cfg.use_critic else None,
        scout=(Scout(horizon=cfg.scout_horizon, reserve=cfg.scout_reserve, seed=cfg.seed)
               if cfg.use_scout else None),
        island=cfg.islands[-1] if cfg.islands else "generalist",
        pool=pool,
        descriptors=(
            LearnedDescriptors(n_dims=len(BD_AXES),
                               refit_every=cfg.descriptor_refit_every,
                               keep_if_overlap=cfg.descriptor_keep_if_overlap)
            if cfg.learned_axes else None),
        spec=spec,
    )
    if cfg.distance_curriculum:
        from .curriculum import DistanceCurriculum
        state.distance = DistanceCurriculum(
            step=cfg.distance_step, advance_share=cfg.distance_advance_share,
            window=cfg.distance_window)

    if cfg.use_shared_policy:
        from ..learning import ppo as _ppo
        if not _ppo.AVAILABLE:
            raise RuntimeError(
                "--shared-policy needs torch, which is not importable "
                f"({_ppo.UNAVAILABLE_REASON}). Install it with "
                "`uv pip install --python .venv/bin/python "
                "--index-url https://download.pytorch.org/whl/cpu torch`. "
                "Refusing to run silently without the thing that was asked "
                "for -- see the CPU-fallback note in envs/batchroll.py.")
        import torch as _torch
        # Seed torch *before* the network exists, because what it decides is the
        # network's initial weights.  Nothing did this: two runs at the same
        # `--seed` started from policies ||dW|| = 7.4 apart in the first actor
        # layer, and `adapters/trainers/search.py` declared `deterministic=True`
        # anyway.  The worker pool seeds itself per shard (`envs/actors.py`),
        # which covers the rollout's exploration noise and not this.
        _torch.manual_seed(int(cfg.seed))
        # TWIST_DIM, not n_modes: the shared policy commands a body twist,
        # which is the same six axes on every machine, where a mode index is a
        # private coordinate that means something different on each.
        # Plus one action for the gait gain when the channel is on.
        state.shared = shared_policy_for(cfg)
        # eps 1e-5 rather than torch's 1e-8; see ``ppo_update``.
        state.shared_opt = _torch.optim.Adam(
            state.shared.parameters(), lr=cfg.shared_lr, eps=1e-5)
        # Its own stream, derived from the same seed but not shared with the
        # one that draws evaluation seeds; see ``SearchState.learner_rng``.
        state.learner_rng = np.random.default_rng(cfg.seed ^ 0x5EED5EED)

    for c in archipelago.curators.values():
        c.scout = state.scout

    telemetry.write("generations", {"kind": "run_start", "config": cfg.__dict__,
                                    "spec": spec.__dict__,
                                    "islands": {k: ISLANDS[k]["note"] for k in cfg.islands
                                                if k in ISLANDS}})
    start_gen = load_state(state) if getattr(cfg, "resume", False) else 0
    if start_gen:
        print(f"resumed {cfg.run_dir} at generation {start_gen} "
              f"({state.evaluated} evaluations, "
              f"{sum(len(a.cells) for a in archipelago.archives.values())} elites)",
              flush=True)
    else:
        seed_archipelago(state, spec)

    order = list(cfg.islands) or ["generalist"]
    pending: list = []
    if start_gen:
        # An island the checkpoint did not have (the triphibian island, for any
        # run checkpointed before 2026-10-03) resumes empty.  It is offered the
        # archipelago's elites its own objective rates highest, as immigrants
        # that must earn their cells, rather than breeding random genomes.
        for name in order:
            col = archipelago.colonists(name, max(int(cfg.batch), 1))
            if col:
                pending.extend(col)
                telemetry.event({"kind": "colonise", "gen": start_gen,
                                 "island": name, "pending": len(col),
                                 "origins": sorted({c["origin"] for c in col})})

    checkpoint_s = None
    for gen in range(start_gen, cfg.generations):
        cost = GenerationCost()
        state.island = order[gen % len(order)]
        # This island's own visit number, which is what the periodic jobs below
        # count.  See ``SearchState.island_visits``.
        visits = state.island_visits.get(state.island, 0)
        state.island_visits[state.island] = visits + 1
        archive = state.archive
        curator = state.curator
        for a in archipelago.archives.values():
            a.generation = gen
            a.draw_depth = int(cfg.reeval_depth)
        regime = curator.update_regime()

        # The generation's candidates are built first and evaluated together, so
        # their panels share one GPU launch.  Built strictly in the order the
        # sequential version built them, and placed in that same order, so the
        # curator sees the same sequence of outcomes.
        #
        # `state.evaluated` used to advance between candidates within a
        # generation, feeding both `genome_id` and the identify cadence.  It
        # cannot now, so a local counter stands in.  The one visible difference:
        # a candidate that throws no longer holds the number back for the next
        # one, so ids within a generation can skip.  That is a naming detail --
        # ids are for tracing, and the identify cadence is a "% every N" that
        # does not care where the phase sits.
        built = []
        counter = state.evaluated
        # N11: some slots re-run archived representatives instead of breeding.
        # Nothing is drawn from ``rng`` when the feature is off, so a run
        # without it reproduces bit for bit.
        picks = []
        if int(cfg.reeval_per_generation) > 0:
            pool_re = [e for c, e in archive.cells.items() if c not in archive.tainted]
            n_re = min(int(cfg.reeval_per_generation), len(pool_re), max(int(cfg.batch) - 1, 0))
            if n_re:
                picks = [pool_re[i] for i in rng.choice(len(pool_re), size=n_re, replace=False)]
        for _ in range(cfg.batch - len(picks)):
            # Immigrants and hybrids are evaluated before anything home-grown,
            # because the whole point of moving them is to find out whether they
            # are worth anything under the receiving island's objective.
            inherited = None
            if pending and pending[0]["island"] == state.island:
                item = pending.pop(0)
                child, operators, parent = item["genome"].copy(), [item["kind"]], None
            else:
                parent = curator.select_parent()
                operators = curator.choose_operators()
                if parent is None:
                    child = random_genome(rng)
                    operators = ["random"]
                else:
                    child, operators = mutate(parent.genome, rng, operators=operators,
                                              n_ops=regime.n_mutations)
                    inherited = (parent.meta.get("policy_promoted")
                                 or parent.meta.get("policy"))
                    if rng.random() < 0.15:
                        other = curator.select_parent()
                        if other is not None and other is not parent:
                            child = crossover(child, other.genome, rng)
                            operators = operators + ["crossover"]

            child.generation = gen
            child.genome_id = f"{state.island[:2]}{gen}_{counter}"
            identify = (counter % max(cfg.identify_axes_every, 1)) == 0
            counter += 1
            built.append((child, inherited, identify, operators, parent,
                          int(rng.integers(1 << 30))))
        for elite in picks:
            stored = bool(MobilityBasis.bases_from_record(elite.meta.get("mobility_basis")))
            built.append((elite.genome.copy(), elite.meta.get("policy"), not stored, ["reeval"], elite, int(rng.integers(1 << 30))))

        stage_log: dict = {}
        if state.pool is not None:
            state.pool.shard_log.clear()
        try:
            buffer = None
            if state.shared is not None:
                from ..learning.ppo import RolloutBuffer
                buffer = RolloutBuffer(shaping=cfg.reward_shaping,
                                       air_turn_reward=getattr(cfg, "air_turn_reward", 0.0))
                _save_scoring_network(state, gen)
            cost.lap("build")
            evaluated = evaluate_candidates(
                [b[0] for b in built], cfg,
                inherited=[b[1] for b in built],
                identify=[b[2] for b in built], spec=spec,
                seeds=[b[5] for b in built],
                bases=[(MobilityBasis.bases_from_record(b[4].meta.get("mobility_basis")) or None)
                       if b[3] == ["reeval"] else None for b in built],
                shared=state.shared, buffer=buffer, pool=state.pool,
                log=stage_log,
                select=_funnel(state, [b[4] for b in built]), cost=cost)
        except Exception as exc:
            telemetry.event({"kind": "error", "gen": gen, "island": state.island,
                             "error": f"{type(exc).__name__}: {exc}"})
            for _c, _i, _id, operators, _p, _s in built:
                if operators != ["reeval"]:
                    curator.credit(operators, "rejected", 0.0)
            evaluated = []

        cost.lap("evaluate")
        gen_diverged = gen_rollouts = 0
        pre = stage_log.get("pre") or {}
        refined = changed = 0
        for j, ((child, _inh, _idf, operators, parent, _sd), got) in enumerate(
                zip(built, evaluated)):
            if got is None:
                if operators != ["reeval"]:
                    curator.credit(operators, "rejected", 0.0)
                continue
            pheno, result, ctrl = got
            if ctrl is not None:
                cost.size(pheno)
            state.evaluated += 1
            curator.evaluations += 1
            gen_diverged += result.diverged_rollouts
            gen_rollouts += result.n_rollouts
            if operators == ["reeval"]:
                if cfg.evaluator == "device":
                    _reevaluate_pooled(state, parent, pheno, result, ctrl)
                else:
                    _reevaluate(state, parent, pheno, result, ctrl)
                continue
            # AK: would this design have landed differently without the
            # refinement steps?  Only a design a step changed can differ, and
            # both answers are asked of the archive as it stands now.
            if j in pre and pre[j] is not result and result.tier > 0:
                refined += 1
                if (_dry_status(state, pheno, pre[j], parent)
                        != _dry_status(state, pheno, result, parent)):
                    changed += 1
            _place(state, child, pheno, result, ctrl, parent, operators)
            if state.distance is not None and result.tier > 0:
                state.distance.observe(result)
        if state.distance is not None:
            moves = state.distance.update()
            if moves:
                state.distance.apply(spec)
                telemetry.event({"kind": "distance_step", "gen": gen,
                                 "moves": moves, **state.distance.report()})
        gbuf = None
        if (state.shared is not None and buffer is not None
                and cfg.shared_learner != "ppo"):
            try:
                gbuf, stage_log["grpo"] = _grpo_rollouts(
                    state, cfg, gen, evaluated, stage_log, spec)
            except Exception as exc:
                telemetry.event({"kind": "error", "gen": gen,
                                 "island": state.island,
                                 "error": f"grpo: {type(exc).__name__}: {exc}"})
        _stage_event(state, gen, stage_log, refined=refined, changed=changed,
                     placed=sum(1 for g in evaluated if g is not None))

        cost.lap("place")

        # --- the shared policy learns from everything the generation saw ----
        if state.shared is not None and buffer is not None:
            from ..learning.ppo import ppo_update
            frac = 1.0
            if cfg.shared_lr_anneal and cfg.generations > 0:
                frac = max(1.0 - gen / float(cfg.generations), 0.0)
            if cfg.shared_learner == "grpo":
                # Trained on the group rollouts alone; the ordinary ones were
                # collected because they are the generation's scores.
                from ..learning.ppo import RolloutBuffer as _RB
                update_buffer = _RB(shaping=cfg.reward_shaping,
                                    air_turn_reward=getattr(cfg, "air_turn_reward", 0.0))
            else:
                update_buffer = buffer
            info = ppo_update(state.shared, update_buffer, lr=cfg.shared_lr,
                              epochs=cfg.shared_epochs,
                              minibatch=cfg.shared_minibatch,
                              target_kl=cfg.shared_target_kl,
                              ent_coef=cfg.shared_ent_coef,
                              lr_fraction=frac,
                              optimiser=state.shared_opt,
                              rng=state.learner_rng,
                              **({"group_buffer": gbuf} if gbuf is not None
                                 else {}))
            # The reward the update actually saw, per segment kind, so a later
            # reading can tell a policy that stopped learning from one that was
            # never given a gradient.  arch31's ppo line reported neither, and
            # the fact that 84.1% of the reward's variance was the domain
            # one-hot had to be recovered from the evaluation events instead.
            rstats = {}
            for t in buffer.trajectories:
                rstats.setdefault(t.tag, []).append(t.terminal_reward)
            telemetry.event({"kind": "ppo", "gen": gen, "island": state.island,
                             "reward_by_tag": {
                                 k: [round(float(np.mean(v)), 4),
                                     round(float(np.std(v)), 4), len(v)]
                                 for k, v in sorted(rstats.items())},
                             "shaping": cfg.reward_shaping,
                             **{k: v for k, v in info.items()}})

        cost.lap("ppo")

        # --- verification, and the critic's only source of truth ------------
        if visits % max(cfg.tier2_every, 1) == 0 and archive.cells:
            t_v = time.perf_counter()
            _verify_and_label(state, gen, spec, rng)
            telemetry.event({"kind": "stage_wall", "gen": gen, "stage": "verify",
                             "wall": round(time.perf_counter() - t_v, 3)})

        cost.lap("tier2")

        # --- the third party ------------------------------------------------
        if visits % max(cfg.audit_every, 1) == 0 and archive.cells:
            t_a = time.perf_counter()
            invalid = _audit(state, gen, spec, rng)
            telemetry.event({"kind": "stage_wall", "gen": gen, "stage": "audit",
                             "wall": round(time.perf_counter() - t_a, 3)})
            if invalid:
                vetoed = state.auditor.review_tightening(
                    state.judge, state.judge_moves, invalid
                )
                if vetoed:
                    telemetry.event({"kind": "judge_veto", "gen": gen,
                                     "vetoed": vetoed,
                                     "invalid_designs": invalid})
            state.judge_moves = []

        cost.lap("audit")

        # --- the judge tightens ---------------------------------------------
        moved = state.judge.maybe_tighten(gen)
        if moved:
            state.judge_moves.extend(moved)
            telemetry.event({"kind": "judge_tighten", "gen": gen, "moves": moved,
                             **state.judge.report()})

        # --- the scout harvests matured lineages ------------------------------
        #
        # Potential is observable in arrears: for a design that has been in the
        # archive a while, the best score any of its descendants reached is a
        # fact, not an opinion.  That is the label.
        if state.scout is not None:
            new = state.scout.harvest(gen)
            if state.scout.due() and state.scout.fit():
                telemetry.event({"kind": "scout_fit", "gen": gen,
                                 "new_labels": new, **state.scout.report()})

        # --- the critic refits ----------------------------------------------
        if state.critic is not None and state.critic.due() and state.critic.fit():
            telemetry.event({"kind": "critic_fit", "gen": gen, **state.critic.report()})

        cost.lap("judge_scout_critic")

        # --- learned descriptor axes ----------------------------------------
        #
        # Read through ``state.descriptors``, never an alias captured before the
        # loop: ``load_state`` replaces the object on resume, and an alias kept
        # pointing at the fresh, empty one -- so a resumed run observed into the
        # restored object and checked the empty one for refits, forever (arch24:
        # seen 3049 against a last refit at 1204, zero refits after resume).
        learned = state.descriptors
        refit_due = learned is not None and learned.due_for_refit()
        skipped_before = learned.skipped if learned is not None else 0
        refitted = refit_due and learned.fit()
        if refit_due and not refitted and learned.skipped > skipped_before:
            # Kept the axes it already had (item P): nothing re-binned, nothing
            # lost -- and the overlap that decided it is on the record.
            telemetry.event({"kind": "descriptor_refit_skipped", "gen": gen,
                             **learned.report()})
        if refitted:
            def _weakest_medium(e):
                # Only a design that clears the c3 bar outranks fitness; below
                # it the tie-break stays fitness, as on every other island.
                w = min(float((e.meta or {}).get(d) or 0.0)
                        for d in ("air", "water", "land"))
                return w if w >= WEAKEST_BARS[1] else 0.0

            def _reproject(e, _d=learned):
                f = e.meta.get("features")
                return _d.project(np.asarray(f, float)) if f else None

            axes = [
                (f"latent{i}", float(lo), float(hi), int(cfg.descriptor_bins))
                for i, (lo, hi) in enumerate(learned.bounds())
            ]
            # One event per refit, carrying the **archipelago** totals and a
            # per-island breakdown.  It used to carry `stats` from outside this
            # loop, which is the last island's numbers and nothing else -- so
            # every judgement ever made about item F ("the archive shrinks 35%
            # across a run") was made on one island out of six or seven.  The
            # totals were never recorded, which is why the item has been
            # deferred three times without ever being measured.
            per, totals = {}, {"before": 0, "after": 0, "merged": 0}
            for name, a in archipelago.archives.items():
                stats = a.rebin(axes, _reproject, priority=_weakest_medium)
                archipelago.curators[name].on_rebin()
                # The curriculum is keyed by cell too, and nothing was re-keying
                # it: arch31 finished with 1,040 stage entries against 251 live
                # cells, 9.6% of them naming a cell that still existed.
                if name in state.curricula:
                    stats.update(state.curricula[name].rebuild_from(a))
                # Parents are drawn from `archive.fronts`, not from
                # `archive.cells` (curator.py, "Drawn from the cells' full
                # Pareto fronts"), and `rebin` re-populates fronts while cells
                # collapse -- so cells lost is not the same as breeding stock
                # lost, and both belong in the record.  arch37 ended at 1.36
                # front members per cell, so the buffer is thin, but it is not
                # nothing and the old event could not tell the difference.
                stats["fronts"] = sum(len(v) for v in (a.fronts or {}).values())
                per[name] = stats
                for k in totals:
                    totals[k] += int(stats.get(k, 0) or 0)
            telemetry.event({"kind": "descriptor_refit", "gen": gen, **totals,
                             "fronts": sum(s.get("fronts", 0) for s in per.values()),
                             "islands": per, **learned.report()})

        cost.lap("refit")

        # --- migration and hybridisation -------------------------------------
        if archipelago.due(gen):
            pending.extend(archipelago.migrate(gen, rng, crossover=crossover))
            telemetry.event({"kind": "migrate", "gen": gen, "pending": len(pending),
                             **archipelago.report()})

        cost.lap("migrate")

        # --- report -----------------------------------------------------------
        report = curator.generation_report()
        report["island"] = state.island
        report["evaluated"] = state.evaluated
        report["tier0_rejected"] = state.tier0_rejected
        report["diverged_rollouts"] = gen_diverged
        report["rollouts"] = gen_rollouts
        # The mission headline.  ``best`` below is whichever island's champion
        # scored highest, which for ten runs in a row was the water island's
        # wingless specialist -- an intentionally partial objective presented
        # as the headline.  What this search is *for* is mission_fraction on
        # the generalist archive, so that is what gets a column of its own,
        # with the fitness<->mission correlation beside it: the number that
        # measured 0.14 on arch30 and prompted the standings blend.
        g_arch = archipelago.archives.get("generalist")
        if g_arch is not None and g_arch.cells:
            pairs = [(e.fitness,
                      float((e.meta or {}).get("mission_fraction", 0.0)))
                     for e in g_arch.cells.values()]
            fits, mfs = zip(*pairs)
            report["mission_best"] = round(max(mfs), 4)
            if (len(pairs) >= 16 and float(np.std(fits)) > 1e-9
                    and float(np.std(mfs)) > 1e-9):
                report["mission_corr"] = round(
                    float(np.corrcoef(fits, mfs)[0, 1]), 4)
        # The triphibian island's own headline: the best weakest medium in its
        # archive, and how many elites clear its ``third`` bar in all three.
        t_arch = archipelago.archives.get("triphibian")
        if t_arch is not None and t_arch.cells:
            weakest = [min(float((e.meta or {}).get(d) or 0.0)
                           for d in ("air", "water", "land"))
                       for e in t_arch.cells.values()]
            report["weakest_best"] = round(max(weakest), 4)
            report["three_media"] = int(sum(w >= WEAKEST_BARS[1] for w in weakest))
        report["elapsed"] = round(time.time() - state.started, 1)
        report["curriculum"] = state.curriculum.report()
        report["judge"] = state.judge.report()
        report["auditor"] = state.auditor.report()
        if state.critic is not None:
            report["critic"] = state.critic.report()
        if state.scout is not None:
            report["scout"] = state.scout.report()
        report["archipelago"] = archipelago.report()
        if state.distance is not None:
            report["distance"] = state.distance.report()
        best = archive.best
        if best is not None:
            report["best"] = {k: v for k, v in best.meta.items()
                              if k not in ("policy", "mobility_axes", "features",
                                           "critic_features", "scout_features")}
            report["best_fitness"] = round(best.fitness, 4)
        cost.lap("report")
        # Where this generation's time and physics steps went (GenerationCost).
        # The checkpoint is written after this line, so the previous one's
        # seconds ride on the next generation's.
        report["cost"] = cost.report()
        # Parent plus workers, MB: arch60 grew 45-65 MB a generation and nothing recorded it.
        report["resident_mb"] = round(_resident_mb())
        if checkpoint_s is not None:
            report["cost"]["checkpoint_prev"] = round(checkpoint_s, 2)
        safety_stop = _resource_stop(report, cfg.memory_ceiling_mb)
        archive.history.append(archive.snapshot())
        telemetry.generation(report)
        if on_generation is not None:
            on_generation(state, report)

        checkpoint_s = None
        if cfg.snapshot_every and gen % int(cfg.snapshot_every) == 0:
            for name, a in archipelago.archives.items():
                a.export_json(Path(cfg.run_dir) / "snapshots"
                              / f"gen{gen:04d}_{name}.json")

        if gen % max(cfg.checkpoint_every, 1) == 0:
            t_ckpt = time.perf_counter()
            for name, a in archipelago.archives.items():
                a.save(Path(cfg.run_dir) / f"archive_{name}.pkl")
                a.export_json(Path(cfg.run_dir) / f"archive_{name}.json")
            save_state(state, gen)
            checkpoint_s = time.perf_counter() - t_ckpt

            # Checked here and nowhere else: the state on disk is current at
            # exactly this point, so stopping now costs nothing but the
            # generations since the last checkpoint.
            rss = _resident_mb()
            if cfg.memory_ceiling_mb and rss > cfg.memory_ceiling_mb:
                telemetry.event({"kind": "memory_stop", "gen": gen,
                                 "resident_mb": round(rss),
                                 "ceiling_mb": cfg.memory_ceiling_mb})
                print(f"\nstopping at generation {gen}: resident set {rss:.0f} MB "
                      f"is over the {cfg.memory_ceiling_mb} MB ceiling.\n"
                      f"the checkpoint is current; continue with:\n"
                      f"  ... --run {cfg.run_dir} --resume\n", flush=True)
                break

        # Polled every generation, not only on the checkpoint cadence: at
        # ``checkpoint_every`` 10 and ~74 s a generation, the cadence alone
        # would make a pause take up to twelve minutes to take effect.  The
        # write below is what makes stopping here as safe as stopping in the
        # block above -- the archives and the learned state go to disk first,
        # and only then does the loop break.
        if safety_stop or should_stop is not None:
            reason = safety_stop or should_stop(gen, report)
            if reason:
                telemetry.event({"kind": "requested_stop", "gen": gen,
                                 "reason": str(reason)})
                for name, a in archipelago.archives.items():
                    a.save(Path(cfg.run_dir) / f"archive_{name}.pkl")
                    a.export_json(Path(cfg.run_dir) / f"archive_{name}.json")
                save_state(state, gen)
                state.stopped_at = gen
                state.stop_reason = str(reason)
                print(f"\nstopping at generation {gen}: {reason}\n"
                      f"the checkpoint is current; continue with:\n"
                      f"  ... --run {cfg.run_dir} --resume\n", flush=True)
                break

    for name, a in archipelago.archives.items():
        a.save(Path(cfg.run_dir) / f"archive_{name}.pkl")
        a.export_json(Path(cfg.run_dir) / f"archive_{name}.json")
    # ``gen``, not ``cfg.generations - 1``.  They are the same when the loop
    # runs to the end and they are not when it stops early, and writing the
    # planned final generation into the checkpoint of a run that stopped at 600
    # would tell ``--resume`` there was nothing left to do.
    save_state(state, gen)
    pool.close()
    telemetry.close()
    return state


def _resource_stop(report, ceiling):
    """Use the existing generation-boundary checkpoint path for soft limits."""
    import os
    temp_file = os.environ.get("DYTISCIDAE_TEMP_MILLIC_FILE")
    limit = os.environ.get("DYTISCIDAE_MAX_TEMP_C")
    if ceiling and report["resident_mb"] > ceiling:
        return f"resident_mb {report['resident_mb']} exceeds {ceiling}"
    if limit or temp_file:
        try:
            threshold = float(limit)
            current = int(Path(temp_file).read_text().strip()) / 1000
            if not 0 < threshold < 150 or not -50 < current < 200:
                raise ValueError("invalid temperature")
        except (OSError, TypeError, ValueError) as exc:
            return f"temperature guard unavailable: {exc}"
        report["cpu_temperature_c"] = current
        if current >= threshold:
            return f"temperature {current} C reached {threshold} C"
    return None


def _resident_mb() -> float:
    """This process and its workers, in MB, or 0.0 where /proc is not there.

    The workers hold most of it -- arch35 was 745 MB in the parent against
    2.0 GB across four children -- so a parent-only reading would have been a
    third of the truth and would never have tripped a ceiling.
    """
    def rss(pid: str | int) -> float:
        try:
            for line in open(f"/proc/{pid}/status"):
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
        except Exception:                                      # noqa: BLE001
            pass
        return 0.0

    total = rss("self")
    if not total:
        return 0.0
    # Deliberately not wrapped in a blanket try: a missing import inside one
    # would be swallowed and this would quietly return the parent's third of
    # the truth, which is exactly what happened while writing it.  Only the
    # per-process reads are guarded, because a worker really can exit between
    # the listdir and the open.
    me = os.getpid()
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as f:
                ppid = int(f.read().split(") ", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        if ppid == me:
            total += rss(entry)
    return total


#: Everything that has to survive a container being reclaimed, beyond the
#: archives themselves.
#:
#: The archives were already written every ``checkpoint_every`` generations and
#: nothing read them back, so a run that was interrupted lost the judge's bars,
#: the curriculum's stages, the critic, the scout and the generation counter --
#: which is to say it lost everything except the designs, and had no way to use
#: even those.  The README promised resumption; the code had checkpointing,
#: which is not the same thing.
_STATE_FILE = "search_state.pkl"


def save_state(state: SearchState, gen: int) -> None:
    """Write the learned state beside the archives."""
    import pickle

    path = Path(state.config.run_dir) / _STATE_FILE
    payload = {
        "generation": gen,
        "evaluated": state.evaluated,
        "tier0_rejected": state.tier0_rejected,
        "judge": state.judge,
        "auditor": state.auditor,
        "critic": state.critic,
        "scout": state.scout,
        "curricula": state.curricula,
        "descriptors": state.descriptors,
        "judge_moves": state.judge_moves,
        "island_visits": dict(state.island_visits),
        "curators": state.archipelago.curators,
        "islands": list(state.archipelago.names),
        # The stream every candidate's evaluation seed is drawn from.  Without
        # it a resumed run draws a different one, so no score survives the
        # boundary and a stored elite cannot be re-measured -- arch38's archived
        # `takeoff_height` of 2.288 m re-measured as 0.000 for exactly that
        # reason.  A plain dict of ints and arrays, not a live object.
        "rng_state": state.rng.bit_generator.state,
        # Y/O: where every transition probe starts, and the evidence toward
        # its next step.  Without it a resume starts every probe at the
        # interface again and the scores on either side of the boundary mean
        # different things.
        "distance": state.distance,
    }
    # The learner's two streams, for the same reason and with the same failure
    # mode one level down.  ``learner_rng_state`` is the minibatch order;
    # ``torch_rng_state`` is the exploration noise every rollout samples with.
    # Without them a resume continues with the checkpointed weights and the
    # checkpointed moments and then takes a *different* sequence of gradient
    # steps from the one the uninterrupted run would have -- which is the
    # optimiser-moment bug again, in the only two places it was still possible.
    if state.learner_rng is not None:
        payload["learner_rng_state"] = state.learner_rng.bit_generator.state
    if state.shared is not None:
        try:
            import torch as _torch
            payload["torch_rng_state"] = (
                _torch.get_rng_state().numpy().copy())
        except Exception as exc:                                  # noqa: BLE001
            print(f"  (torch rng state not saved: {type(exc).__name__}: {exc})",
                  flush=True)
    # Adam's moments.  The network was checkpointed and its optimiser was not,
    # so a resumed run continued with a warm network and a cold optimiser -- the
    # first updates after a resume behaved like the first updates of a run, and
    # nothing said so.  Stored as arrays for the same reason the network is:
    # a pickled optimiser is a hostage to the torch version that wrote it.
    if state.shared_opt is not None:
        try:
            osd = state.shared_opt.state_dict()
            payload["shared_opt_state"] = {
                "state": {int(pid): {k: (v.detach().cpu().numpy()
                                         if hasattr(v, "detach") else v)
                                     for k, v in st.items()}
                          for pid, st in (osd.get("state") or {}).items()},
                "param_groups": osd.get("param_groups"),
            }
        except Exception as exc:                                  # noqa: BLE001
            print(f"  (optimiser state not checkpointed: {exc})", flush=True)
    # The shared policy is the most expensive learned thing in the run -- every
    # generation's transitions went into it -- and it was the one piece of
    # learned state the checkpoint did not carry, so an interrupted run resumed
    # with a randomly initialised network and no sign that it had.  Stored as a
    # state_dict rather than the module: a pickled nn.Module is a hostage to the
    # torch version that wrote it.
    if state.shared is not None:
        payload["shared_state"] = {
            k: v.detach().cpu().numpy() for k, v in state.shared.state_dict().items()
        }
        payload["shared_shape"] = (state.shared.n_obs, state.shared.n_modes)
        # A dated copy beside the rolling checkpoint.  ``search_state.pkl`` is
        # overwritten every time, so a finished run says what the policy ended
        # as and nothing about how it got there -- and the question arch31
        # could not answer was exactly whether the policy was converging or
        # random-walking under a gradient that turned every generation (99% of
        # its updates past generation 400 stopped on the KL bound while nothing
        # improved).  A few thousand floats per checkpoint makes that
        # answerable afterwards.
        snaps = Path(state.config.run_dir) / "policy_snapshots"
        snaps.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(snaps / f"gen{gen:05d}.npz",
                            **payload["shared_state"])
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(payload, f)
    tmp.replace(path)  # atomic: a half-written checkpoint is worse than none

    # And the portable form beside it.  This file pickles live `Judge`,
    # `Curator` and `Curriculum` objects, so it is hostage to this package's
    # class layout as well as to torch; `ops/checkpoint.py` writes the same
    # learned state as arrays and JSON, which is what a checkpoint has to be to
    # be used, fine-tuned or continued from outside the run that made it.
    try:
        from ..ops import checkpoint as _ck
        _ck.write(state, gen)
    except Exception as exc:                                      # noqa: BLE001
        print(f"  (portable checkpoint not written: "
              f"{type(exc).__name__}: {exc})", flush=True)


def _save_scoring_network(state: "SearchState", gen: int) -> None:
    """The shared network exactly as it scores generation ``gen``.

    ``policy_snapshots/`` is written with the checkpoint, every
    ``checkpoint_every`` generations and *after* that generation's update, so
    no snapshot is the network any elite was scored with -- a film re-driving
    an elite scored at generation 25 had the choice of generation 20's
    post-update network or 40's.  This is the one that scored ``gen``: written
    before its evaluation, a few tens of kilobytes each.
    """
    try:
        d = Path(state.config.run_dir) / "scoring_networks"
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"gen{gen:05d}.npz", **{
            k: v.detach().cpu().numpy() for k, v in state.shared.state_dict().items()})
    except Exception as exc:                                      # noqa: BLE001
        print(f"  (scoring network for gen {gen} not saved: {exc})", flush=True)


def load_state(state: SearchState) -> int:
    """Restore a previous run into ``state``.  Returns the generation to start at.

    Returns 0 and changes nothing if there is no checkpoint, so ``--resume`` on a
    fresh directory is simply a normal run rather than an error.
    """
    import pickle

    run_dir = Path(state.config.run_dir)
    path = run_dir / _STATE_FILE
    d: dict = {}
    if path.exists():
        try:
            with open(path, "rb") as f:
                d = pickle.load(f)
        except Exception as exc:  # truncated or written by an older version
            print(f"  (state checkpoint unreadable: {exc}; "
                  "recovering the archives only)", flush=True)

    # Archives are loaded whether or not the state file is there.  They are the
    # expensive thing -- every cell is an evaluation someone paid for -- and the
    # first version of this returned early when the state file was missing,
    # which threw away a recoverable archive to avoid resuming without a judge.
    # A run checkpointed by an older build, or one whose state file was being
    # written when the machine went away, has archives and nothing else, and
    # that is worth a great deal more than starting over.
    for name in state.archipelago.names:
        a_path = run_dir / f"archive_{name}.pkl"
        if a_path.exists():
            restored = Archive.load(a_path)
            live = state.archipelago.archives[name]
            live.cells = restored.cells
            live.fronts = getattr(restored, "fronts", {})
            live.tainted = restored.tainted
            live.history = restored.history
            # Including the generation it was written at.  Leaving this out is
            # invisible with a state file and ruinous without one: the fallback
            # below reads it, so a thirty-generation run recovered from archives
            # alone restarted at generation 1 and redid all of them.  Found only
            # by running the recovery against a live run's directory rather than
            # a two-generation fixture.
            live.generation = restored.generation
            # The grid itself is learned state.  A descriptor refit moved the
            # axes and re-filed every elite; restoring the cells onto the
            # constructor's hand-picked axes silently undoes that, so every
            # resumed run searched on the grid `learned_axes` was meant to
            # replace (arch24 at gen 500 still carried the hand-picked axes).
            live.axes = restored.axes
            live.names = restored.names
            live.lo = restored.lo
            live.hi = restored.hi
            live.bins = restored.bins

    state.evaluated = int(d.get("evaluated", 0))
    state.tier0_rejected = int(d.get("tier0_rejected", 0))
    if state.distance is not None and d.get("distance") is not None:
        state.distance = d["distance"]
        if state.spec is not None:
            state.distance.apply(state.spec)
    # Per-island visit counts.  A checkpoint written before these existed has
    # none; reconstructing them from the generation number is exact, because
    # the rotation is deterministic -- island i is active on every generation
    # with ``gen % n == i``.
    if d.get("island_visits"):
        state.island_visits.update(dict(d["island_visits"]))
    else:
        names = list(d.get("islands") or state.archipelago.names)
        n = max(len(names), 1)
        g = int(d.get("generation", 0))
        for i, name in enumerate(names):
            state.island_visits[name] = (g - i + n - 1) // n if g > i else 0
    for attr in ("judge", "auditor", "critic", "scout", "descriptors"):
        if d.get(attr) is not None:
            setattr(state, attr, d[attr])

    # A restored judge carries the ratchets it was pickled with, and a ratchet
    # is a metric name plus a bar.  When the ladder changes metric the bar stops
    # meaning anything -- and nothing errors, because both quantities are still
    # published: arch38's water ratchet tracked `max_depth` while the ladder was
    # rebuilt on `depth_gain`, so a resume would have gone on tightening a bar
    # against a number the ladder no longer reads.  Quiet wrongness is the worst
    # kind here, so say it and start that domain's bar again.
    if state.judge is not None:
        from .judge import HEADLINE, Ratchet
        changed = []
        for dom, (metric, lower, floor) in HEADLINE.items():
            r = state.judge.ratchets.get(dom)
            if r is None or getattr(r, "metric", None) == metric:
                continue
            changed.append(f"{dom}: {r.metric} -> {metric}")
            state.judge.ratchets[dom] = Ratchet(
                metric=metric, lower_is_better=lower, floor=floor,
                quantile=state.judge.quantile)
        if changed:
            print(f"  (the ladder changed metric since this checkpoint; "
                  f"{'; '.join(changed)} -- those bars start again rather than "
                  "tighten against a quantity the ladder no longer reads)",
                  flush=True)
            state.telemetry.event({"kind": "ratchet_metric_changed",
                                   "changed": changed})
    if d.get("curricula"):
        state.curricula.update(d["curricula"])
        # A checkpoint written before the blend became a moving quantity has
        # Curriculum objects with no handover state at all -- unpickling a
        # dataclass restores the attributes it was saved with, not the ones the
        # class has now, so the defaults never run.  Resuming such a run would
        # die on the first scoring call.  Restoring at zero is also the right
        # answer rather than merely a safe one: the handover is evidence about
        # the population, that evidence was never gathered, and it re-earns
        # itself within a window.
        for cur in state.curricula.values():
            if not hasattr(cur, "_handover"):
                cur._handover = 0.0
            # The ranking window became per-stage on 2026-09-01.  A checkpoint
            # from before that holds a flat list of (island, curriculum) pairs,
            # which the new code would index by stage and die on.  The pairs
            # are not recoverable into stages -- nothing recorded which stage
            # each came from -- so they are dropped, and the windows re-earn
            # themselves within ``window`` evaluations.
            if not isinstance(getattr(cur, "_recent", None), dict):
                cur._recent = {}
            if not hasattr(cur, "window"):
                cur.window = 256
            for attr, default in (("min_rank_samples", 12),
                                  ("handover_floor", 0.25)):
                if not hasattr(cur, attr):
                    setattr(cur, attr, default)
    # The shared policy, if this run has one and the checkpoint carried one of
    # the same shape.  Without this a resumed --shared-policy run restarts PPO
    # from a random network while every other learned thing continues, which is
    # the worst of both: the archive keeps scores earned by a trained policy and
    # the policy that earned them is gone.
    if state.shared is not None and d.get("shared_state"):
        import torch as _torch
        shape = tuple(d.get("shared_shape") or ())
        if shape == (state.shared.n_obs, state.shared.n_modes):
            # ``strict=False``: a checkpoint written before the observation
            # normalisation existed carries no ``obs_mean``/``obs_var``, and
            # refusing to load the weights over a missing pair of buffers would
            # throw away the one thing the checkpoint was written for.  The
            # buffers then start from their identity values and re-earn
            # themselves within an update.  Anything actually missing is
            # reported rather than swallowed.
            missing, unexpected = state.shared.load_state_dict(
                {k: _torch.as_tensor(v) for k, v in d["shared_state"].items()},
                strict=False)
            if missing or unexpected:
                state.telemetry.event({"kind": "shared_policy_partial_load",
                                       "missing": list(missing),
                                       "unexpected": list(unexpected)})
        else:
            print(f"  (checkpointed shared policy is {shape}, this run wants "
                  f"({state.shared.n_obs}, {state.shared.n_modes}); "
                  f"starting it from scratch)", flush=True)
            state.telemetry.event({"kind": "shared_policy_shape_mismatch",
                                   "stored": list(shape),
                                   "want": [state.shared.n_obs,
                                            state.shared.n_modes]})

    # Adam's moments, if this run has an optimiser and the checkpoint carried
    # one.  Without this a resumed run continued with a warm network and a cold
    # optimiser: the moments start at zero, so the first updates take the full
    # step a fresh run's would, against weights that are already fitted.  Loud
    # on failure rather than silent, because the symptom -- a resume that
    # regresses for a few generations and recovers -- looks like noise.
    if state.shared_opt is not None and d.get("shared_opt_state"):
        try:
            import torch as _torch
            osd = d["shared_opt_state"]
            state.shared_opt.load_state_dict({
                "state": {int(pid): {k: (_torch.as_tensor(v)
                                         if isinstance(v, np.ndarray) else v)
                                     for k, v in st.items()}
                          for pid, st in (osd.get("state") or {}).items()},
                "param_groups": osd.get("param_groups") or [],
            })
        except Exception as exc:                                  # noqa: BLE001
            print(f"  (optimiser state not restored: "
                  f"{type(exc).__name__}: {exc}; PPO continues with cold "
                  "moments)", flush=True)
            state.telemetry.event({"kind": "optimiser_state_not_restored",
                                   "error": f"{type(exc).__name__}: {exc}"})

    # And the seed stream, so the resumed half of a run draws the seeds the
    # uninterrupted one would have.
    if d.get("rng_state"):
        try:
            state.rng.bit_generator.state = d["rng_state"]
        except Exception as exc:                                  # noqa: BLE001
            print(f"  (rng state not restored: {exc}; seeds after this point "
                  "are a different stream)", flush=True)

    # The learner's two streams.  Loud on failure for the reason the optimiser
    # moments are: a resume that quietly takes a different sequence of gradient
    # steps looks exactly like ordinary run-to-run noise.
    if state.learner_rng is not None and d.get("learner_rng_state"):
        try:
            state.learner_rng.bit_generator.state = d["learner_rng_state"]
        except Exception as exc:                                  # noqa: BLE001
            print(f"  (learner rng not restored: {exc}; PPO's minibatch order "
                  "after this point is a different stream)", flush=True)
            state.telemetry.event({"kind": "learner_rng_not_restored",
                                   "error": f"{type(exc).__name__}: {exc}"})
    if state.shared is not None and d.get("torch_rng_state") is not None:
        try:
            import torch as _torch
            state_arr = np.asarray(d["torch_rng_state"], dtype=np.uint8)
            _torch.set_rng_state(_torch.as_tensor(state_arr, dtype=_torch.uint8))
        except Exception as exc:                                  # noqa: BLE001
            print(f"  (torch rng not restored: {type(exc).__name__}: {exc}; "
                  "exploration noise after this point is a different stream)",
                  flush=True)
            state.telemetry.event({"kind": "torch_rng_not_restored",
                                   "error": f"{type(exc).__name__}: {exc}"})

    # Say so when a resumed archive's controllers cannot be inherited.
    #
    # `_controller_for` transfers stored weights only when the shape matches and
    # silently starts from zeros when it does not, which is right per candidate
    # -- weights fitted against a different observation mean nothing here.  Held
    # across a whole archive it is a different event: widening the observation
    # from 14 channels to 19 makes every policy in every run before it
    # untransferable, and 240 discarded controllers should not look like a
    # normal resume.
    want = Policy(n_obs=TriphibianEnv.OBS_DIM, n_modes=state.config.n_modes,
                  hidden=state.config.policy_hidden,
                  gain=bool(getattr(state.config, "gait_gain", False))).n_weights
    stored, mismatched = 0, 0
    for a in state.archipelago.archives.values():
        for e in a.cells.values():
            w = (e.meta or {}).get("policy")
            if w:
                stored += 1
                mismatched += len(w) != want
    if mismatched:
        print(f"  ({mismatched} of {stored} stored controllers do not fit this "
              f"policy shape ({want} weights) and start from zeros; "
              f"--promotion-refine-steps re-earns them at verification)",
              flush=True)
        state.telemetry.event({"kind": "policy_shape_mismatch",
                               "stored": stored, "mismatched": mismatched,
                               "want": want})

    state.judge_moves = list(d.get("judge_moves", []))
    for name, cur in (d.get("curators") or {}).items():
        if name in state.archipelago.curators:
            # The curator holds the archive by reference; rebind it to the one
            # this process just restored rather than the pickled copy.
            cur.archive = state.archipelago.archives[name]
            cur.curriculum = state.curricula.get(name)
            cur.scout = state.scout
            state.archipelago.curators[name] = cur

    if "generation" in d:
        return int(d["generation"]) + 1
    # No state file, but archives exist: they record the generation they were
    # written at.  Everything learned is gone and has to be relearned, which the
    # judge and the critic will do from the population that is still there.
    filled = [a for a in state.archipelago.archives.values() if a.cells]
    if not filled:
        return 0
    return max(a.generation for a in filled) + 1


def seed_archipelago(state: SearchState, spec: MissionSpec) -> None:
    """Seed every island from the same archetypes.

    The same seeds everywhere on purpose.  The islands differ in what they
    *reward*, not in what they start from, so any divergence between them after
    a few hundred generations is attributable to the objective rather than to
    the draw.

    The seeds go through the batched evaluator, like every other generation.
    They used to go one at a time through ``evaluate_candidate``, which meant
    the whole seeding phase ran on the numpy solver with no GPU batching at all:
    175 s of a run's 228 s pre-loop cost, at 8.75 s per seed against 4.8 s per
    candidate once batched.  Nothing about seeding needs the singular path --
    it was simply written before there was a batched one.
    """
    cfg = state.config
    seeds: list[Genome] = list(seed_population(state.rng, cfg.n_reference_seeds))
    seeds += [random_genome(state.rng) for _ in range(cfg.n_random_seeds)]
    for i, g in enumerate(seeds):
        g.genome_id = f"seed{i}"

    seed_seeds = [int(state.rng.integers(1 << 30)) for _ in seeds]
    try:
        # With the shared policy, as every child is scored: `_place` stamps
        # `scored_with_shared_policy` from `state.shared`, and the film drives
        # the elite with the network that scored its generation (gen 0's is
        # this one, no update has run), so a seed scored without it did not
        # reproduce (2026-10-10: `land.command_reversal` 0 recorded, 0.52 on
        # film, once the competence floor made a seed the top elite).
        evaluated = evaluate_candidates(
            seeds, cfg, identify=True, spec=spec, seeds=seed_seeds,
            shared=state.shared, pool=state.pool)
    except Exception:
        return

    for g, got in zip(seeds, evaluated):
        if got is None:
            continue
        pheno, result, ctrl = got
        state.evaluated += 1
        # One evaluation, filed on every island: the physics is the same, only
        # the scoring differs, so re-simulating per island would buy nothing.
        for name in state.archipelago.names:
            state.island = name
            state.curator.evaluations += 1
            _place(state, g.copy(), pheno, result, ctrl, parent=None, operators=["seed"])


def _with_shared(state: SearchState, ctrl):
    """A controller whose policy is the sum the batched evaluator would apply.

    Tier-2 runs the single-machine path, which takes one policy, so it saw only
    the per-candidate half of a control law whose other half was present when
    the Tier-1 score it is checking was earned.  The critic is trained on the
    ratio between the two numbers, so the missing half was being charged to the
    design.
    """
    if state.shared is None or ctrl is None:
        return ctrl
    from ..envs.evaluate import SharedController, SummedPolicy
    return SharedController(
        params=ctrl.params, bases=ctrl.bases,
        policy=SummedPolicy(own=ctrl.policy, shared=state.shared,
                            n_modes=state.config.n_modes))


def _refine_population(phenos, ctrls, results, cfg, *, spec, seed, population,
                       shared=None, pool=None, log=None, cost=None):
    """One (1+lambda) step on every candidate's policy weights, in one batch
    with the noise-free re-score (IMPL_1010 P2).  The best trial replaces the
    controller only if it beats the baseline, as in the (1+1) step."""
    import time as _time

    sigma = float(getattr(cfg, "controller_refine_sigma", 0.1))
    rng = np.random.default_rng(int(seed) ^ 0x9E3779B9)
    k = len(ctrls)
    owners, trials = [], []
    for i, c in enumerate(ctrls):
        w = c.policy.weights if c.policy is not None else None
        if w is None or w.size == 0:
            continue
        for _ in range(int(population)):
            trials.append(Controller(params=c.params, bases=c.bases,
                                     policy=_copy_policy(c.policy, w + rng.normal(0.0, sigma, size=w.shape))))
            owners.append(i)
    nb = k if shared is not None else 0
    t0 = _time.perf_counter()
    with _phase(cost, "evaluate.refine"):
        got = batchroll_eval(list(phenos[:nb]) + [phenos[i] for i in owners],
                             list(ctrls[:nb]) + trials, cfg, spec=spec, seed=int(seed),
                             shared=shared, pool=pool)
    if shared is not None:
        results = list(got[:k])
    base = [float(r.mission_fraction) for r in results]
    best = list(base)
    for j, i in enumerate(owners):
        tr = got[nb + j]
        if refinement_improves(tr, results[i], best[i]):
            best[i] = float(tr.mission_fraction)
            ctrls[i].policy = trials[j].policy
            results[i] = tr
    if log is not None:
        log["refine_wall"] = round(_time.perf_counter() - t0, 3)
        log["refine_base"], log["refine_best"] = base, best
    return results


def _refined_controllers_for(state: SearchState, elites, phenos, spec, rng, log=None):
    """The elites' controllers, refined together at the moment they are promoted.

    Refining every candidate every generation costs a full batched Tier-1 per
    step, which is why ``controller_refine_steps`` defaults to zero and why the
    500-generation runs selected bodies on the strength of a controller nothing
    had optimised.  Promotion is the affordable place to spend that budget: the
    search has already decided this design is worth a Tier-2, and there are at
    most three per verification round, so the cost scales with promotions
    rather than with population.

    It also puts the refinement where its result is worth most.  A refined
    controller found here is stored back on the elite, so the archive's record
    of what a design can do is made with a controller that was actually tuned
    for it, and every child that inherits from this cell starts from those
    weights rather than from its parent's untuned ones.

    **One batch, through the pool, from the recorded basis (ROADMAP AL).**
    Until 2026-09-30 each promotion was a batch of one in the parent with the
    four workers idle -- arch44's promote generations ran a median 405 s over a
    plain one, 7.5% of the run -- and each re-identified the elite's axes at a
    fresh seed, handing Tier-2 a basis its Tier-1 score was not earned with.
    The basis it *was* earned with is on the elite (``mobility_basis``, the one
    the film reproduces scores from); only an elite without one is identified,
    and ``identify_axes`` per machine (AN) lets the two share the batch.

    Returns one controller or ``None`` per elite; ``None`` makes the caller
    behave exactly as it did before refinement existed.
    """
    cfg = state.config
    steps = int(getattr(cfg, "promotion_refine_steps", 0))
    out = [None] * len(elites)
    if steps <= 0 or not elites:
        return out

    ctrls, slots, need_id = [], [], []
    for k, (elite, pheno) in enumerate(zip(elites, phenos)):
        policy = _controller_for(pheno, elite.genome, cfg,
                                 elite.meta.get("policy_promoted") or elite.meta.get("policy"))
        if policy is None or policy.weights.size == 0:
            continue
        bases = MobilityBasis.bases_from_record(elite.meta.get("mobility_basis"))
        ctrls.append(Controller(params=None, policy=policy, bases=bases or None))
        slots.append(k)
        need_id.append(not bases)
    if not ctrls:
        return out

    group = [phenos[k] for k in slots]
    seed = int(rng.integers(1 << 30))
    # A baseline to refine from.  With a shared policy `_refine_controllers`
    # re-scores at its mean before anything is kept, so this call is needed
    # only to identify the elites that carry no basis, or when there is no
    # shared policy to re-score with.
    if any(need_id) or state.shared is None:
        base = _batched(state.pool, group, spec=spec, controllers=ctrls,
                        segment_seconds=cfg.segment_seconds,
                        identify_axes=need_id, seed=seed,
                        shared=state.shared, n_modes=cfg.n_modes)
    else:
        base = [None] * len(group)
    keep = [i for i, c in enumerate(ctrls) if c.bases]
    for i, c in enumerate(ctrls):
        out[slots[i]] = c
    if keep:
        sub = [group[i] for i in keep], [ctrls[i] for i in keep], [base[i] for i in keep]
        rlog: dict = {}
        if getattr(cfg, "promotion_refine_parallel", True):
            _refine_population(*sub, cfg, spec=spec, seed=int(rng.integers(1 << 30)),
                               population=steps, shared=state.shared, pool=state.pool, log=rlog)
        else:
            _refine_controllers(*sub, cfg, spec=spec, seed=int(rng.integers(1 << 30)), steps=steps,
                                shared=state.shared, pool=state.pool, log=rlog)
        if log is not None:
            log["by_elite"] = {slots[keep[j]]: (rlog["refine_base"][j], rlog["refine_best"][j])
                               for j in range(len(keep)) if "refine_base" in rlog}
    return out


def _verification_job(pheno, law, spec, seconds, competences, seed_1_5, seed_2,
                      label_all_media=False):
    """One promotion's Tier-1.5 leg and Tier-2 mission, where a worker can run it.

    Module-level and free of the search state so ``ActorPool.map`` can ship it
    (ROADMAP AL): a round's promotions used to run these one after another in
    the parent while the four workers sat idle.  Everything that reads or
    writes the search -- the budget, the critic, the elite's meta -- stays in
    the parent, in ``_verify_and_label``, in the order it always ran.

    Returns ``(tier1_5, tier2, walls)``; ``tier1_5`` is a segment, an error
    string, or ``None`` when the leg is disabled, and ``tier2`` a result or an
    error string.
    """
    import time as _time

    t1 = _time.perf_counter()
    leg = None
    if seconds > 0.0:
        try:
            leg = evaluate_tier1_5(pheno, spec=spec, controller=law,
                                   seconds=seconds, seed=seed_1_5,
                                   competences=competences)
        except Exception as exc:
            leg = f"{type(exc).__name__}: {exc}"
    t2 = _time.perf_counter()
    try:
        r2 = evaluate_tier2(pheno, spec=spec, controller=law, seed=seed_2,
                            label_all_media=label_all_media)
    except Exception as exc:
        r2 = f"{type(exc).__name__}: {exc}"
    return leg, r2, (round(t2 - t1, 3), round(_time.perf_counter() - t2, 3))


def _tier1_5(elite, seg, seconds: float, competences: dict) -> dict:
    """One 60 s leg on a promotion candidate, and what it retained.

    Placed at promotion rather than in the generation loop because this is the
    only place the cost is affordable: at most three promotions per
    verification round, against sixteen candidates per generation.  Run by
    ``_verification_job``; this turns what it returned into telemetry.

    Reported, not enforced.  What the retention distribution looks like is an
    open measurement -- the number this exists to produce -- and gating Tier-2
    on it before that distribution is known would be choosing a threshold from
    nothing, which is the habit the rest of this file is written against.  It
    also happens to be the pair the critic learns from, so a gate would remove
    the ground truth that would justify the gate.

    Returns telemetry fields, empty when the leg is disabled.
    """
    if seg is None:
        return {}
    if isinstance(seg, str):
        return {"tier1_5_error": seg}
    dom = seg.domain.value
    short = competences.get(dom, 0.0)
    out = {
        "tier1_5_domain": dom,
        "tier1_5_seconds": seconds,
        "tier1_5_competence": round(float(seg.competence), 4),
        "tier1_5_short": round(short, 4),
        "tier1_5_retention": (round(float(seg.competence) / short, 3)
                              if short > 1e-4 else None),
        "tier1_5_failure": seg.failure,
    }
    # Kept on the elite as well, so the archive on disk carries it and the
    # correlation can be computed from a finished run without replaying the
    # event log.
    elite.meta["tier1_5"] = [dom, out["tier1_5_competence"], out["tier1_5_short"]]
    return out


def _verify_and_label(state: SearchState, gen: int, spec, rng) -> None:
    """Tier-2 the best of this island, and teach the critic what it found.

    This is the critic's only ground truth.  Everything it knows about the gap
    between a cheap score and a real one comes from these pairs, which is why
    verification is worth its cost even when the archive is not being pruned.
    """
    cfg = state.config
    archive, curator = state.archive, state.curator
    chosen, phenos = [], []
    for elite in curator.promotion_candidates(3):
        if not curator.should_promote(elite):
            continue
        try:
            phenos.append(build(elite.genome))
            chosen.append(elite)
        except Exception as exc:
            state.telemetry.event({"kind": "error", "gen": gen, "stage": "tier2",
                                   "error": f"{type(exc).__name__}: {exc}"})
    if not chosen:
        curator.prune()
        return
    t0 = time.perf_counter()
    try:
        rlog: dict = {}
        refined = _refined_controllers_for(state, chosen, phenos, spec, rng, log=rlog)
    except Exception as exc:
        state.telemetry.event({"kind": "error", "gen": gen, "stage": "promotion_refine",
                               "error": f"{type(exc).__name__}: {exc}"})
        refined = [None] * len(chosen)
    refine_wall = round(time.perf_counter() - t0, 3)

    # The seeds in the order the one-at-a-time loop drew them -- Tier-1.5's,
    # then Tier-2's, elite by elite -- and then every elite's two legs at once,
    # one per worker (AL).
    seconds = float(getattr(cfg, "tier1_5_seconds", 0.0))
    jobs, comps = [], []
    for elite, p2, ctrl2 in zip(chosen, phenos, refined):
        c = {k: float(elite.meta.get(k, 0.0) or 0.0) for k in ("air", "water", "land")}
        s15 = int(rng.integers(1 << 30)) if seconds > 0.0 else 0
        jobs.append((p2, _with_shared(state, ctrl2), spec, seconds, c, s15,
                     int(rng.integers(1 << 30)), bool(cfg.tier2_label_all_media)))
        comps.append(c)
    t1 = time.perf_counter()
    done = (state.pool.map(_verification_job, jobs) if state.pool is not None
            else [_verification_job(*j) for j in jobs])
    verify_wall = round(time.perf_counter() - t1, 3)

    state.telemetry.event(dict(kind="verification_batch", gen=gen, island=state.island,
                               dispatched=len(jobs), returned=len(done),
                               verify_wall=verify_wall, refine_wall=refine_wall))
    for ki, (elite, p2, ctrl2, c, (seg, r2, (w15, w2))) in enumerate(zip(
            chosen, phenos, refined, comps, done)):
        # Asked again: a promotion earlier in this round can have spent the
        # budget, which is what the one-at-a-time loop used to see.
        if not curator.should_promote(elite):
            state.telemetry.event(dict(kind="verification_unused", gen=gen, island=state.island,
                                       cell=list(elite.cell), tier1_5_wall=w15, tier2_wall=w2))
            continue
        try:
            if isinstance(r2, str):
                raise RuntimeError(r2)
            long_leg = _tier1_5(elite, seg, seconds, c)
            walls = {"refine_wall": refine_wall, "tier1_5_wall": w15,
                     "tier2_wall": w2, "verify_wall": verify_wall}
            f2 = fitness(p2, r2)
            curator.record_promotion(elite, f2)
            if ctrl2 is not None and ctrl2.policy is not None:
                # Keep what the refinement found.  Verification is the one
                # place the search pays for a design twice, and discarding the
                # better controller it just bought would make the second
                # payment worthless to everyone except the critic.
                # Beside the policy that earned the elite's recorded scores,
                # not over it.  Overwriting "policy" left six of arch41's
                # archive entries pairing Tier-1 numbers with weights that were
                # never scored at Tier-1 -- a record nothing could reproduce.
                # Inheritance and re-promotion read this first.
                elite.meta["policy_promoted"] = ctrl2.policy.weights.tolist()
                # And say that these weights were *fitted to this body*, rather
                # than inherited from a parent.  Most archive entries carry a
                # policy; only these were optimised.  The distillation study
                # needs to tell the two apart, and reconstructing it afterwards
                # meant cross-referencing the promote events against cells.
                elite.meta["policy_refined"] = int(
                    getattr(cfg, "promotion_refine_steps", 0))
            cheap = float(elite.meta.get("mission_fraction", 0.0))
            # Every promotion is a label, a zero cheap score included: arch45's
            # four Tier-2 successes all had a Tier-1 mission of zero, and a
            # `cheap > 1e-4` gate here dropped all four (and 124 more).
            if state.critic is not None:
                state.critic.observe(elite.meta.get("critic_features"), r2)
            state.telemetry.event({"kind": "promote", "gen": gen,
                                   "island": state.island, "cell": list(elite.cell),
                                   "tier2_legs": r2.verification_legs,
                                   "tier2_steps": r2.steps,
                                   "tier2_fitness": round(f2, 4),
                                   "tier2_fraction": round(r2.mission_fraction, 4),
                                   "tier1_fraction": round(cheap, 4),
                                   # What the critic was labelled with, so a
                                   # finished run's labels can be replayed;
                                   # None is a medium Tier-2 never ran.
                                   "tier2_media": {
                                       k: (None if not np.isfinite(v) else round(float(v), 4))
                                       for k, v in zip(CRITIC_TARGETS, expensive_outcome(r2))},
                                   # And what Tier-1 said about the same three
                                   # media, so a promotion carries both sides of
                                   # the gap without a join against the evaluate
                                   # events (docs/PAPERS_2610.md §3).  From the
                                   # meta, not ``c``: a missing medium is None,
                                   # not a measured zero (CLAUDE.md rule 4).
                                   "tier1_media": {
                                       k: (None if elite.meta.get(k) is None
                                           else round(float(elite.meta[k]), 4))
                                       for k in CRITIC_TARGETS},
                                   **long_leg, **walls,
                                   "refine_parallel": bool(getattr(cfg, "promotion_refine_parallel", True)),
                                   "refine_base": (rlog.get("by_elite") or {}).get(ki, (None, None))[0],
                                   "refine_best": (rlog.get("by_elite") or {}).get(ki, (None, None))[1],
                                   "exploit": r2.exploit, "notes": r2.notes[:3]})
            if r2.exploit:
                curator.quarantine(elite.descriptor, r2.exploit, elite.genome)
                state.telemetry.exploit({"gen": gen, "reason": r2.exploit,
                                         "cell": list(elite.cell), "stage": "tier2"})
        except Exception as exc:
            state.telemetry.event({"kind": "error", "gen": gen, "stage": "tier2",
                                   "error": f"{type(exc).__name__}: {exc}"})
    curator.prune()


def _audit(state: SearchState, gen: int, spec, rng) -> list:
    """Audit the designs the critic is most suspicious of.

    Returns the ladder measurements of every design it invalidated -- not a
    count.  The count was enough to say "something failed an audit" and not
    enough to say *which bar it moved*, so the veto rolled back every domain
    whenever any design anywhere was invalidated.

    Suspicion is used to *aim* the expensive check, not to punish -- a critic
    that can smell an exploit is most useful for deciding where to spend an
    audit.  Where it has no opinion the audit falls back to the best designs,
    which is where an undetected exploit would be doing the most damage anyway.
    """
    cfg = state.config
    archive = state.archive
    if not archive.cells:
        return 0

    def suspicion(e):
        if state.critic is None:
            return 0.0
        f = e.meta.get("critic_features")
        return state.critic.suspicion(np.asarray(f, float)) if f else 0.0

    ranked = sorted(archive.cells.values(),
                    key=lambda e: (-suspicion(e), -e.fitness))
    invalid: list[dict] = []
    for elite in ranked[: cfg.audits_per_review]:
        try:
            pheno = build(elite.genome)
        except Exception:
            continue

        # The audit re-runs the experiment that was scored, perturbed, and
        # nothing else.  It used to run with no controller at seed 0 and
        # compare that against a score earned by the elite's own policy plus
        # the shared one at its own seed -- and since the task is drawn from
        # the seed, against a different task too.  arch40 invalidated 25 of
        # its 42 audits on that comparison, with held-out ratios of 2.1 and
        # 4.5: the base was not the thing being perturbed.  The base is now
        # re-measured under the same law, so the ratio is the perturbation's.
        own = _controller_for(pheno, elite.genome, cfg, elite.meta.get("policy"))
        law = _with_shared(state, Controller(params=None, policy=own))
        seed0 = int(elite.meta.get("eval_seed") or 0)

        def reevaluate(seed=seed0, perturb=None, _p=pheno, _c=law):
            return evaluate_tier1(
                _p, spec=spec, controller=_c, segment_seconds=cfg.segment_seconds,
                identify_axes=True, seed=seed, perturb=perturb,
            )

        base_result = reevaluate()

        class _Cheap:
            mission_fraction = float(base_result.mission_fraction)
            # The re-measured segments, so the held-out check can take each
            # medium's retention (with ``{}`` here it never ran: arch48's
            # mission was always 0).  No ``mechanical_output_j``, so the energy
            # check still has nothing to read, as before.
            segments: dict = dict(base_result.segments)

        rep = state.auditor.audit(pheno, _Cheap(), reevaluate=reevaluate, seed=seed0,
                                  name=str(elite.meta.get("body_plan", "?")))
        state.telemetry.event({"kind": "audit", "gen": gen, "island": state.island,
                               "cell": list(elite.cell), **rep.summary()})
        if rep.invalid:
            invalid.append(elite.meta.get("ladder_measurements") or {})
            archive.remove(elite.cell)
            state.curriculum.forget(elite.cell)
            if state.critic is not None:
                state.critic.observe_invalid(elite.meta.get("critic_features"))
    return invalid
