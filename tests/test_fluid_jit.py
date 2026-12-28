"""The compiled fluid step computes what the numpy one does.

`physics.fluid_jit` holds numba kernels for `FluidSolver.apply`'s per-strip
arithmetic, switched on by `fluid.use_compiled(True)` (or
``DYTISCIDAE_FLUID_JIT=1``).  The numpy code is the reference.  This suite
holds the two together:

* the coefficient kernels on random inputs (`table_coefficients`, a
  `SectionPolar`, the default laws) and the numpy reductions the kernel
  re-implements (`einsum`, pairwise sums, `interp`);
* whole `apply` calls.  Real machines are stepped, and at every step `apply`
  runs from one saved state on both paths; the loads written into the data
  (``xfrc_applied``, ``qfrc_applied``), the inertia and damping published into
  the model and every piece of state the solver carries must agree to
  `TOL` relative.  The suite prints the largest difference it finds: on the
  machine it was written on that is 0 (bit-identical).

It also checks that the comparison compares something: the numpy path twice
from the same saved state reproduces itself exactly (the saved state is
complete), and a call the kernel does not carry takes the numpy path.

Needs numpy, MuJoCo and numba; prints ``[skip]`` without them.

Run:  MUJOCO_GL=disable PYTHONPATH=. python tests/test_fluid_jit.py
"""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "disable")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FAILURES: list[str] = []
SKIPPED: list[str] = []
#: Whole-`apply` comparisons made, and how many were bit-identical (printed).
TALLY = {"calls": 0, "exact": 0}

#: The largest relative difference allowed between the two paths.
TOL = 1e-9


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def skip(name: str, why: str) -> None:
    print(f"  [skip] {name}  ({why})")
    SKIPPED.append(name)


def missing() -> str:
    """Why the suite cannot run here, or ''."""
    for mod in ("numpy", "mujoco", "numba"):
        try:
            __import__(mod)
        except Exception as exc:                                  # noqa: BLE001
            return f"{mod} not importable: {type(exc).__name__}"
    return ""


def needs_the_stack(test):
    """Run ``test``, or report it skipped where numpy, MuJoCo or numba is
    missing (also when `tools/mutate.py` calls one function on its own)."""
    def run() -> None:
        why = missing()
        if why:
            skip(test.__name__, why)
        else:
            test()
    run.__name__ = test.__name__
    return run


# ------------------------------------------------------- saving and comparing

SOLVER_STATE = ("_prev_t", "_prev_vn", "_prev_ma", "_primed", "_prev_mbody", "_prev_rho", "diag")
PARTS = {"_unsteady": ("x", "s", "rev", "primed"),
         "_inflow": ("w", "_count"),
         "_damping": ("last_b", "_count", "_wet_ref", "_prev_pos", "_stale")}
MODEL_STATE = ("body_mass", "body_inertia", "dof_damping")
DATA_STATE = ("xfrc_applied", "qfrc_applied")


def save(solver, data) -> dict:
    """Everything one `apply` reads and writes, copied."""
    out = {("solver", k): copy.deepcopy(getattr(solver, k)) for k in SOLVER_STATE}
    for part, names in PARTS.items():
        for k in names:
            out[(part, k)] = copy.deepcopy(getattr(getattr(solver, part), k))
    for k in MODEL_STATE:
        out[("model", k)] = getattr(solver.model, k).copy()
    for k in DATA_STATE:
        out[("data", k)] = getattr(data, k).copy()
    return out


def load(solver, data, state: dict) -> None:
    for (where, k), v in state.items():
        if where == "model":
            getattr(solver.model, k)[:] = v
        elif where == "data":
            getattr(data, k)[:] = v
        else:
            setattr(solver if where == "solver" else getattr(solver, where), k, copy.deepcopy(v))


def flat(state: dict) -> dict:
    """The saved state as named float arrays (the diagnostics by field)."""
    import dataclasses

    import numpy as np
    out = {}
    for (where, k), v in state.items():
        if dataclasses.is_dataclass(v):
            for f in dataclasses.fields(v):
                out[f"{where}.{k}.{f.name}"] = np.array([float(getattr(v, f.name))])
        elif v is None:
            out[f"{where}.{k}"] = np.zeros(0)
        else:
            out[f"{where}.{k}"] = np.atleast_1d(np.asarray(v, dtype=float))
    return out


class Compared:
    """Running totals of a comparison between the two paths."""

    def __init__(self) -> None:
        self.calls = 0
        self.compiled = 0
        self.worst = 0.0
        self.where = ""
        self.unequal = 0
        self.self_check_bad = 0
        self.shape_bad = 0
        self.moved = 0.0
        self.clamped = 0

    def add(self, a: dict, b: dict) -> None:
        import numpy as np
        for k, x in a.items():
            y = b[k]
            if x.shape != y.shape:
                self.shape_bad += 1
                continue
            if x.size == 0:
                continue
            same = (x == y) | (np.isnan(x) & np.isnan(y))
            if same.all():
                continue
            self.unequal += 1
            diff = float(np.max(np.abs(np.where(same, 0.0, x - y)))) / max(float(np.max(np.abs(x))), 1e-300)
            if diff != diff:
                diff = float("inf")
            if diff > self.worst:
                self.worst, self.where = diff, k

    def line(self) -> str:
        if self.unequal == 0:
            return f"{self.calls} calls, largest difference 0 (bit-identical)"
        return (f"{self.calls} calls, largest relative difference {self.worst:.3g} in {self.where}, "
                f"{self.unequal} arrays not bit-identical")


def twin(solver, data, stats: Compared, self_check_every: int = 7):
    """Replace ``solver.apply`` by one that runs both paths from the same
    state and records how they differ; the compiled result is what is kept."""
    import numpy as np

    from dytiscidae.physics import fluid
    plain = type(solver).apply

    def apply(d, t):
        start = save(solver, d)
        fluid.use_compiled(False)
        plain(solver, d, t)
        ref = save(solver, d)
        if stats.calls % self_check_every == 0:
            load(solver, d, start)
            plain(solver, d, t)
            again = Compared()
            again.add(flat(ref), flat(save(solver, d)))
            stats.self_check_bad += again.unequal + again.shape_bad
        load(solver, d, start)
        fluid.use_compiled(True)
        stats.compiled += int(fluid._COMPILED is not None and solver._compiled_ready())
        out = plain(solver, d, t)
        fluid.use_compiled(False)
        got = save(solver, d)
        before = stats.unequal
        stats.add(flat(ref), flat(got))
        TALLY["calls"] += 1
        TALLY["exact"] += int(stats.unequal == before and stats.shape_bad == 0)
        stats.clamped += int(ref[("solver", "diag")].clamped)
        stats.moved = max(stats.moved, float(np.abs(ref[("data", "xfrc_applied")]).max()))
        stats.calls += 1
        return out

    solver.apply = apply


def report(name: str, stats: Compared, expect_compiled: bool = True) -> None:
    check(f"{name}: the two paths agree to {TOL:g}",
          stats.calls > 0 and stats.shape_bad == 0 and stats.worst <= TOL, stats.line())
    check(f"{name}: the numpy path repeats itself from the saved state", stats.self_check_bad == 0,
          f"{stats.self_check_bad} arrays differed")
    check(f"{name}: there was a load to compare", stats.moved > 0.0, f"largest |xfrc| {stats.moved:.3g}")
    if expect_compiled:
        check(f"{name}: every call went through the kernel", stats.compiled == stats.calls,
              f"{stats.compiled} of {stats.calls}")
    else:
        check(f"{name}: no call went through the kernel", stats.compiled == 0, f"{stats.compiled} of {stats.calls}")


# ------------------------------------------------------------------ kernels


@needs_the_stack
def test_the_reductions_are_numpys() -> None:
    print("\n[the kernel's sums and reads are numpy's]")
    import numpy as np
    from numba import njit

    from dytiscidae.physics import fluid_jit as J
    rng = np.random.default_rng(11)

    @njit
    def dots(a, b):
        return np.array([J._dot(a[i, 0], a[i, 1], a[i, 2], b[i, 0], b[i, 1], b[i, 2]) for i in range(len(a))])

    @njit
    def norms(a):
        return np.array([J._norm(a[i, 0], a[i, 1], a[i, 2]) for i in range(len(a))])

    @njit
    def pw(a):
        return J._pw(a, 0, len(a))

    @njit
    def interp(x, xp, fp):
        return np.array([J._interp(v, xp, fp, len(xp)) for v in x])

    @njit
    def powers(c):
        return (np.array([np.power(v, 3.0) for v in c]), np.array([np.power(v, 4.0) for v in c]),
                np.array([np.power(1.81e-5, 1.0 - v) * np.power(1.08e-3, v) for v in c]))

    a, b = rng.normal(size=(20000, 3)), rng.normal(size=(20000, 3)) * 10 ** rng.uniform(-3, 3, (20000, 1))
    check("einsum over three terms", bool(np.array_equal(dots(a, b), np.einsum("ni,ni->n", a, b))))
    check("norm of a row", bool(np.array_equal(norms(b), np.linalg.norm(b, axis=1))))
    bad = 0
    for n in list(range(1, 300)) + [511, 1000, 4097]:
        x = rng.normal(size=n) * 10 ** rng.uniform(-3, 3, n)
        bad += int(pw(x) != x.sum())
    check("pairwise sum, 1 to 4097 terms", bad == 0, f"{bad} lengths differ")
    xp = np.sort(rng.uniform(-0.2, 0.4, 17))
    fp = rng.normal(size=17)
    x = np.concatenate([rng.uniform(-0.5, 0.7, 5000), xp, [xp[0] - 1.0, xp[-1] + 1.0]])
    check("interp, with its ends and knots", bool(np.array_equal(interp(x, xp, fp), np.interp(x, xp, fp))))
    c = rng.uniform(0.0, 1.0, 20000)
    p3, p4, mu = powers(c)
    d = max(float(np.abs(p3 - c**3).max()), float(np.abs(p4 - c**4).max()),
            float(np.abs(mu / (1.81e-5 ** (1.0 - c) * 1.08e-3**c) - 1.0).max()))
    check("powers", d <= 1e-15, f"largest difference {d:.3g}")


@needs_the_stack
def test_the_coefficient_kernels_are_the_numpy_laws() -> None:
    print("\n[the coefficient kernels on random inputs]")
    import numpy as np
    from numba import njit

    from dytiscidae.physics import fluid
    from dytiscidae.physics import fluid_jit as J
    rng = np.random.default_rng(5)
    n = 40000
    alpha = rng.uniform(-np.pi / 2, np.pi / 2, n)
    alpha[: n // 2] = rng.uniform(-0.5, 0.5, n // 2)
    alpha_e = alpha + rng.normal(0.0, 0.05, n)
    re = 10 ** rng.uniform(0.0, 7.0, n)
    ar = np.where(rng.random(n) < 0.3, 1e6, rng.uniform(0.2, 12.0, n))
    lev = rng.uniform(-0.2, 1.2, n)
    camber = np.where(rng.random(n) < 0.3, 0.0, rng.uniform(-0.09, 0.09, n))

    def worst(a, b):
        return max(float(np.max(np.abs(x - y)) / max(float(np.max(np.abs(x))), 1e-300)) for x, y in zip(a, b))

    fluid.use_compiled(False)
    ref = fluid.table_coefficients(alpha, re, ar, lev, alpha_e, camber)
    ref_w = fluid._stall(alpha, re, camber, ar, "table")[1]
    check("the switch turns on", fluid.use_compiled(True))
    got = fluid.table_coefficients(alpha, re, ar, lev, alpha_e, camber)
    got_w = fluid._stall(alpha, re, camber, ar, "table")[1]
    fluid.use_compiled(False)
    d = worst(ref + (ref_w,), got + (got_w,))
    check("table_coefficients and its stall weight", d <= TOL, f"largest relative difference {d:.3g}")
    check("table_coefficients moved", float(np.abs(ref[0]).max()) > 0.5 and float(np.abs(ref[1]).max()) > 0.5)

    K = fluid._jit_constants()

    @njit
    def default_law(alpha, re, ar, lev, alpha_e, camber, law, K, tab):
        cl, cd, w = np.empty(len(alpha)), np.empty(len(alpha)), np.empty(len(alpha))
        for i in range(len(alpha)):
            cl[i] = J._lift(alpha[i], re[i], ar[i], lev[i], alpha_e[i], camber[i], law, K, *tab)
            cd[i] = J._drag(alpha[i], re[i], ar[i], cl[i], lev[i], camber[i], law, K, *tab)
            w[i] = J._stall_w(alpha[i], re[i], camber[i], ar[i], law, K, *tab)
        return cl, cd, w

    for law in ("legacy", "plate"):
        cl = fluid.lift_coefficient(alpha, re, ar, lev, alpha_e, camber, law)
        cd = fluid.drag_coefficient(alpha, re, ar, cl, lev, camber, law)
        w = fluid._stall(alpha, re, camber, ar, law)[1]
        d = worst((cl, cd, w), default_law(alpha, re, ar, lev, alpha_e, camber, fluid._JIT_LAW[law], K, J._TAB))
        check(f"lift, drag and stall weight, law {law!r}", d <= TOL, f"largest relative difference {d:.3g}")

    # a measured section: one and several Reynolds numbers, with and without a
    # lift run, each way of carrying the drag past its table
    a1 = np.radians(np.linspace(-6.0, 11.0, 18))
    tabs = [(r, a1[: 18 - k], 0.3 + 5.5 * a1[: 18 - k] - 0.01 * k, 0.012 + 0.2 * a1[: 18 - k] ** 2 + 1e-3 * k)
            for k, r in enumerate((6.0e4, 1.0e5, 2.0e5))]
    a2 = np.radians(np.linspace(-6.0, 22.0, 29))
    lifts = [(r, a2, np.minimum(0.3 + 5.5 * a2, 1.25 + 0.05 * k - 2.0 * (a2 - 0.2) ** 2))
             for k, r in enumerate((6.0e4, 2.0e5))]
    for name, tables, lift_tables, past in (
            ("one table", tabs[:1], None, "normal"), ("three tables", tabs, None, "normal"),
            ("with lift runs", tabs, lifts, "normal"), ("one lift run, extend", tabs, lifts[:1], "extend"),
            ("with lift runs, hold", tabs, lifts, "hold")):
        sec = fluid.SectionPolar("test", tables, lift_tables, past)
        ref = sec.coefficients(alpha, re, ar, lev, alpha_e)
        got = J._section_coefficients(alpha, re, ar, lev, alpha_e, K, J.pack_section(sec))
        d = worst(ref, got)
        check(f"SectionPolar.coefficients, {name}", d <= TOL, f"largest relative difference {d:.3g}")


# ----------------------------------------------------------------- machines


def flapper(domain: str, z: float, vz: float = 0.0):
    sys.path.insert(0, str(ROOT / "experiments" / "flapper"))
    import s0b_t5e_machine as M
    return M.make(domain, motor="x4", fill=0.0, dt=1e-4, pose=dict(x=0, y=0, z=z, vx=0, vz=vz))


def references(mc, steps: int, seed: int):
    """Bounded joint references: a few sines per joint inside its range."""
    import numpy as np
    rng = np.random.default_rng(seed)
    m = mc.m
    lo, hi = m.jnt_range[mc.jid, 0], m.jnt_range[mc.jid, 1]
    free = hi <= lo
    lo, hi = np.where(free, -0.6, lo), np.where(free, 0.6, hi)
    mid, half = 0.5 * (lo + hi), 0.45 * (hi - lo)
    w = rng.uniform(40.0, 260.0, (3, len(lo)))
    ph = rng.uniform(0.0, 2 * np.pi, (3, len(lo)))
    t = np.arange(steps)[:, None, None] * mc.dt
    return mid + half * np.sin(w * t + ph).mean(axis=1)


@needs_the_stack
def test_the_flapper_steps_the_same_on_both_paths() -> None:
    print("\n[the flapper (experiments/flapper, T5e): apply on both paths at every step]")
    cases = (("afloat", "water", 0.2, 0.0, 300), ("entering the water", "water", 0.12, -3.0, 400),
             ("under water", "water", -0.6, 0.0, 200), ("in air", "air", 1.5, 0.0, 300))
    for entrainment in (True, "wetting"):
        for name, domain, z, vz, steps in cases:
            mc = flapper(domain, z, vz)
            s = mc.env.solver
            s.entrainment = entrainment
            stats = Compared()
            twin(s, mc.d, stats)
            for q_ref in references(mc, steps, seed=steps):
                mc.step(q_ref)
            report(f"flapper {name}, entrainment {entrainment!r}", stats)


def plan_machine(plan: str, domain: str):
    from dytiscidae.core import bodyplans
    from dytiscidae.core.phenotype import build
    from dytiscidae.envs.triphibian import Domain, TriphibianEnv
    env = TriphibianEnv(build(getattr(bodyplans, plan)()))
    env.reset({"water": Domain.WATER, "air": Domain.AIR}[domain], randomise=False)
    return env


def drive(env, steps: int, seed: int, plunge: bool = False) -> None:
    """Step a seed plan with random bounded controls, the solver's `apply`
    ahead of each rigid-body step as the harnesses call it."""
    import mujoco
    import numpy as np
    rng = np.random.default_rng(seed)
    m, d = env.model, env.data
    if plunge:
        d.qpos[2] = 0.25
        d.qvel[2] = -4.0
        d.qvel[0] = 2.0
        mujoco.mj_forward(m, d)
    lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
    bounded = hi > lo
    for k in range(steps):
        if k % 5 == 0:
            u = rng.uniform(-1.0, 1.0, m.nu)
            d.ctrl[:] = np.where(bounded, lo + 0.5 * (u + 1.0) * (hi - lo), u)
        d.xfrc_applied[:] = 0.0
        env.solver.apply(d, d.time)
        mujoco.mj_step(m, d)


@needs_the_stack
def test_seed_plans_step_the_same_on_both_paths() -> None:
    print("\n[seed plans: apply on both paths at every step]")
    for plan in ("beetle", "gannet", "eel"):
        for entrainment in (True, "wetting"):
            for domain, plunge in (("water", False), ("air", False), ("air", True)):
                env = plan_machine(plan, domain)
                env.solver.entrainment = entrainment
                stats = Compared()
                twin(env.solver, env.data, stats)
                drive(env, 250, seed=3, plunge=plunge)
                report(f"{plan} {'entering the water' if plunge else 'in ' + domain}, "
                       f"entrainment {entrainment!r}", stats)


@needs_the_stack
def test_every_solver_option_takes_the_same_branch() -> None:
    print("\n[each solver option, one at a time, on the gannet entering the water]")
    import numpy as np

    from dytiscidae.physics import fluid
    from dytiscidae.physics.medium import SeaState
    sys.path.insert(0, str(ROOT / "experiments" / "flapper"))
    import sections

    def cambered(env):
        p = env.solver.panels
        p.camber[:] = np.where(p.kind == fluid.WING, np.where(np.arange(p.n) % 3 == 0, -0.03, 0.045), 0.0)

    def section(name):
        def f(env):
            cambered(env)
            env.solver.section = sections.load(name)
        return f

    def flow(env):
        env.solver.medium.wind = np.array([3.0, -1.0, 0.5])
        env.solver.medium.current = np.array([-0.4, 0.2, 0.1])

    def scales(env):
        env.solver.cd_scale, env.solver.lift_scale, env.solver.added_mass_scale = 1.3, 0.7, 1.6

    options = {
        "stall_law legacy": lambda e: setattr(e.solver, "stall_law", "legacy"),
        "stall_law plate": lambda e: (cambered(e), setattr(e.solver, "stall_law", "plate")),
        "stall_law legacy, cambered, cop insect": lambda e: (
            cambered(e), setattr(e.solver, "stall_law", "legacy"), setattr(e.solver, "cop_law", "insect")),
        "cambered": cambered,
        "section": section("goe417a"),
        "section with lift runs": section("goe417a+lift"),
        "section, drag extended": section("goe417a+lift+extend"),
        "section, drag held, cop plate": lambda e: (section("goe417a+lift+hold")(e),
                                                    setattr(e.solver, "cop_law", "plate")),
        "cop_law plate": lambda e: setattr(e.solver, "cop_law", "plate"),
        "cop_law insect": lambda e: setattr(e.solver, "cop_law", "insect"),
        "cop_law plate, stall_law plate": lambda e: (
            cambered(e), setattr(e.solver, "cop_law", "plate"), setattr(e.solver, "stall_law", "plate")),
        "camber_moment": lambda e: (cambered(e), setattr(e.solver, "camber_moment", True)),
        "camber_moment, stall_law plate": lambda e: (
            cambered(e), setattr(e.solver, "camber_moment", True), setattr(e.solver, "stall_law", "plate")),
        "unsteady off": lambda e: setattr(e.solver, "unsteady", False),
        "inflow off": lambda e: setattr(e.solver, "inflow", False),
        "inflow off, no machine aspect ratio": lambda e: (
            setattr(e.solver, "inflow", False), setattr(e.solver, "_machine_ar", None)),
        "quasi_static": lambda e: setattr(e.solver, "quasi_static", True),
        "wing_added_mass_tensor off": lambda e: setattr(e.solver, "wing_added_mass_tensor", False),
        "implicit_damping off": lambda e: setattr(e.solver, "implicit_damping", False),
        "entrainment off": lambda e: setattr(e.solver, "entrainment", False),
        "entrainment wetting": lambda e: setattr(e.solver, "entrainment", "wetting"),
        "wind and current": flow,
        "the auditor's scales": scales,
        "thrown at 150 m/s": lambda e: e.data.qvel.__setitem__(slice(0, 3), (150.0, 40.0, -90.0)),
    }
    limited = 0
    for name, setup in options.items():
        env = plan_machine("gannet", "air")
        setup(env)
        stats = Compared()
        twin(env.solver, env.data, stats)
        drive(env, 120, seed=9, plunge=True)
        report(name, stats)
        limited += stats.clamped
    check("the force limiter engaged in some of these calls", limited > 0, f"{limited} calls")

    print("\n[what the kernel does not carry takes the numpy path]")
    for name, setup in {
        "waves": lambda e: setattr(e.solver.medium, "sea_state", SeaState(amplitude=0.05)),
        "record_state": lambda e: setattr(e.solver, "record_state", True),
    }.items():
        env = plan_machine("gannet", "air")
        setup(env)
        stats = Compared()
        twin(env.solver, env.data, stats)
        drive(env, 40, seed=9, plunge=True)
        report(name, stats, expect_compiled=False)
    env = plan_machine("gannet", "air")
    env.solver.cop_law = "nonsense"
    fluid.use_compiled(True)
    try:
        env.solver.apply(env.data, 0.0)
        raised = False
    except ValueError:
        raised = True
    finally:
        fluid.use_compiled(False)
    check("an unknown centre-of-pressure law still raises with the switch on", raised)


@needs_the_stack
def test_the_switch_can_change_between_two_steps() -> None:
    print("\n[switching paths mid-run leaves the trajectory where it was]")
    import numpy as np

    from dytiscidae.physics import fluid

    def run(pattern):
        mc = flapper("water", 0.12, -3.0)
        refs = references(mc, 240, seed=2)
        for k, q_ref in enumerate(refs):
            fluid.use_compiled(pattern(k))
            mc.step(q_ref)
        fluid.use_compiled(False)
        return np.concatenate([mc.d.qpos, mc.d.qvel])

    ref = run(lambda k: False)
    for name, pattern in (("compiled throughout", lambda k: True), ("every other step", lambda k: k % 2 == 0),
                          ("in blocks of 37", lambda k: (k // 37) % 2 == 1)):
        got = run(pattern)
        d = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
        check(f"{name}: the state after 240 steps", d <= TOL,
              "bit-identical" if d == 0.0 else f"largest relative difference {d:.3g}")


# ----------------------------------------------------------------------- main


@needs_the_stack
def test_the_motors_energy_does_not_follow_the_time_step() -> None:
    """The same half-second of flapping at steps of 1 and 0.1 ms.  ``Machine.step`` reads the energy from the torque the
    implicit step applied; read from ``actuator_force``, which is formed before it, the coarse step's is far too high
    (T5e's hover: 2,330 W/kg at 1 ms against 1,096 at 0.1 ms, 2026-12-23)."""
    import tempfile

    import numpy as np
    print("\n[the flapper's motor energy at two time steps]")
    sys.path.insert(0, str(ROOT / "experiments" / "flapper"))
    import s0b_t5e_machine as M
    kept, M.CALIB = M.CALIB, Path(tempfile.mkdtemp()) / "calib.json"      # `make` stores what it finds; not into the results
    try:
        got = {}
        for dt in (1e-3, 1e-4):
            mc = M.make("air", motor="x4", fill=0.0, dt=dt, pose=dict(x=0, y=0, z=3.0, vx=0, vz=0.0))
            n, w = len(mc.aid), 2.0 * np.pi * 6.0
            _, N, _, _, w0ts = mc._motor_constants()
            lo, hi = mc.m.jnt_range[mc.jid, 0], mc.m.jnt_range[mc.jid, 1]
            lo, hi = np.where(hi <= lo, -0.5, lo), np.where(hi <= lo, 0.5, hi)
            mid, half, ph = 0.5 * (lo + hi), 0.3 * (hi - lo), 0.7 * np.arange(n)
            before = 0.0                                                   # what the reading of before 2026-12-23 books
            for k in range(int(round(0.35 / dt))):
                t = k * dt
                v0 = mc.d.qvel[mc.dof].copy()
                mc.step(mid + half * np.sin(w * t + ph) * min(1.0, t / 0.1), half * w * np.cos(w * t + ph) * min(1.0, t / 0.1))
                f = mc.d.actuator_force[mc.aid]
                before += float((f * v0 + (f / N) ** 2 * w0ts).sum()) * dt
            got[dt] = (float(mc.E_elec.sum()), before)
        (a, old_a), (b, old_b) = got[1e-3], got[1e-4]
        check("the energy at 1 ms is that at 0.1 ms within 8 %", abs(a / b - 1.0) <= 0.08, f"{a:.1f} against {b:.1f} J ({a / b - 1:+.1%})")
        check("read from actuator_force it is not, so this check can tell", old_a / old_b - 1.0 > 0.16, f"{old_a:.1f} against {old_b:.1f} J ({old_a / old_b - 1:+.1%})")
    finally:
        M.CALIB = kept


def main() -> int:
    print("=" * 68)
    print("fluid_jit: the compiled fluid step against the numpy one")
    print("=" * 68)
    tests = (test_the_reductions_are_numpys, test_the_coefficient_kernels_are_the_numpy_laws,
             test_the_flapper_steps_the_same_on_both_paths, test_the_motors_energy_does_not_follow_the_time_step,
             test_seed_plans_step_the_same_on_both_paths,
             test_every_solver_option_takes_the_same_branch, test_the_switch_can_change_between_two_steps)
    for test in tests:
        test()

    print("\n" + "=" * 68)
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        return 1
    print(f"whole-apply comparisons: {TALLY['calls']}, bit-identical: {TALLY['exact']}")
    tail = f", {len(SKIPPED)} skipped" if SKIPPED else ""
    print(f"all compiled-fluid checks passed{tail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
