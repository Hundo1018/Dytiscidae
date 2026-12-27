"""A body that is free to turn (`body_step` of experiments/field/flow3.h since 2026-12-26), against what is known without a card.

    MUJOCO_GL=disable PYTHONPATH=. python3 tests/test_turn3.py

In a vacuum a machine that beats its wing pushes on nothing: what its wing gains in momentum and in moment of momentum its body loses.  The
body's velocity and its rate of turn are found in one equation of six numbers, so the turn is held to the same account as the going was
before it.  What is left over at any one moment is what the equation foretold wrongly of the step to come and puts right in the next, and
the pull that keeps a sheet's swing from growing (`Shell.damp`), which holds it to the body's frame and to nothing that pushes back.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "field"))
import evaluate3 as e3                                              # noqa: E402
import flow3_bench as fb                                            # noqa: E402
import machine3 as m3                                               # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILURES.append(name)


def turned(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def by(w):
    a = np.linalg.norm(w)
    if a == 0:
        return np.eye(3)
    k = w / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def momenta(B, d, own, inertia):
    """(the body's momentum, its sheets', the body's moment of momentum about the box's corner, its sheets') at the end of the step just made."""
    K = B.K
    b = np.asarray(B.b.get(B.bodies))[d].astype(float)
    S, P = (np.asarray(B.b.get(a))[K * d:K * (d + 1)].astype(float) for a in (B.S[B.cur], B.P))
    v, w = b[3:6], b[20:23]
    R = by(w) @ turned(B.stands()[d, :4])
    p, L, ps, Ls = own * v, np.cross(b[:3] + v, own * v) + R @ np.diag(inertia) @ R.T @ w, np.zeros(3), np.zeros(3)
    for s, sh in enumerate(B.machines[d]["sheets"]):
        N = sh.n1 * sh.n2
        x, u, m = S[s, :3, :N].T, S[s, 3:6, :N].T, B.H[K * d + s].share * (P[s, m3.MS].reshape(-1)[:N] + P[s, m3.ME].reshape(-1)[:N])
        ps, Ls = ps + (m[:, None] * u).sum(0), Ls + (m[:, None] * np.cross(x, u)).sum(0)
    return p, ps, L, Ls


def beaten(own, inertia, T, turn, beats=4):
    """A wing that flaps and leads on a body in a vacuum: the greatest of |body's + sheets'| over the greatest of the sheets', for the momentum and
    for its moment, past the first beat; and how far the body has turned at the most, degrees."""
    sh = fb.sheet(Rl=24.0, W=10.0, n=(9, 5), at=(19.0, 3.0, 24.3), mass=8.0, D=(1200.0, 400.0, 300.0), amp=0.0, twist=0.0, T=T, fixed=2, flap=[0, 0.5, 0, 0, 0], lead=[0, 0, 0.4, 0, 0])
    B = m3.Batch([dict(tiles=(6, 5, 12))], [dict(sheets=[sh], kind="open", at=(24.0, 0.0, 22.0))], nu=0.02, sponge=4)
    P = np.asarray(B.b.get(B.P))[0]
    B.dry(3)
    B.free(0, own + float(B.H[0].share * (P[m3.MS].sum() + P[m3.ME].sum())), held=e3.HOLD, axes=(1, 1, 1), turn=turn, inertia=inertia)
    off, big, far = np.zeros(2), np.zeros(2), 0.0
    for k in range(16 * beats):
        B.dry(T // 16)
        p, ps, L, Ls = momenta(B, 0, own, inertia)
        big = np.maximum(big, [np.linalg.norm(ps), np.linalg.norm(Ls)])
        far = max(far, 2 * np.degrees(np.arcsin(min(1.0, float(np.linalg.norm(B.stands()[0, 1:4]))))))
        if k >= 16:
            off = np.maximum(off, [np.linalg.norm(p + ps), np.linalg.norm(L + Ls)])
    return off / big, far


def test_in_a_vacuum_what_the_wing_gains_the_body_loses():
    (p, l), far = beaten(2e5, (2e7, 2e7, 2e7), 400, (1, 1, 1))
    check("a body a hundred times its wing's mass: the momentum and its moment each sum to nothing within 2 % of the wing's", p < 0.02 and l < 0.02, f"{p:.2%} and {l:.2%}; it turns {far:.2f} degrees at the most")
    (p, l), far = beaten(2e3, (2e4, 3e4, 4e4), 1600, (1, 1, 1))
    check("a body as light as its wing, a hundredth of the wing's moment of inertia, turns twenty degrees to and fro and does not run away; "
          "the moment of momentum is kept as well as the momentum is, within 3 points, and both within 12 %", 10.0 < far < 40.0 and l < p + 0.03 and p < 0.12 and l < 0.12, f"{p:.1%} and {l:.1%}; {far:.1f} degrees")
    (p, l), far = beaten(2e3, (2e4, 3e4, 4e4), 1600, (0, 0, 0))
    check("the same body held in its attitude does not turn at all, and the hand that holds it takes the moment: it does not sum to nothing", far == 0.0 and l > 0.5, f"{l:.0%} left over")
    (p, l), far = beaten(2e3, (2e4, 3e4, 4e4), 1600, (0, 1, 0))
    check("let turn about one axis only, it turns about that one", 0.0 < far < 40.0, f"{far:.1f} degrees")


def plate(frac, angle=0.1, U=0.05, W=16.0, Rl=24.0, nu=1.25e-4):
    """A stiff flat plate in a stream, nose up by ``angle``, on a pivot across the stream at ``frac`` of its chord, with its mirror image:
    (the moment about the pivot while it is held, the force on it [3], how far it has turned every 50 steps once it is let go)."""
    y, x = np.meshgrid(np.linspace(0, Rl, 9), np.linspace(0, W, 6), indexing="ij")
    px, pz = 10.0 + frac * W, 20.3
    X = np.stack([px + (x + 10.0 - px) * np.cos(angle), y + 0.5, pz - (x + 10.0 - px) * np.sin(angle)], -1)
    sh = m3.Sheet.plain(X, 1.0, 1.0, (100.0, 100.0, 50.0), fixed=np.ones(x.shape, int), closed=(True, False, False, False))
    B = m3.Batch([dict(tiles=(6, 5, 10))], [dict(sheets=[sh], kind="mirror-y", far=(U, 0.0, 0.0), at=(px, 0.0, pz))], nu=nu)
    P = np.asarray(B.b.get(B.P))[0]
    mass = 2 * float(B.H[0].share * (P[m3.MS].sum() + P[m3.ME].sum()))
    B.free(0, mass, held=e3.HOLD, axes=(0, 0, 0), turn=(0, 1, 0), inertia=(1e12, 1e12, 1e12))        # as good as held, and its sheet rides on it already
    B.advance(600)
    B.read()
    B.advance(100)
    r = B.read()[0, 0] / 100
    still = 2 * float(np.arcsin(B.stands()[0, 2]))
    B.bodies[0, 23:26] = 0.0
    B.free(0, mass, held=e3.HOLD, axes=(0, 0, 0), turn=(0, 1, 0), inertia=(1.0, 1.0, 1.0))
    out = []
    for _ in range(12):
        B.advance(50)
        out.append(2 * float(np.arcsin(np.clip(B.stands()[0, 2], -1, 1))))
    return -r[7], -r[3:6], np.array(out), still


def test_a_plate_in_a_stream_turns_about_its_pivot_as_its_centre_of_pressure_has_it():
    """Thin-wing theory puts the lift of a flat plate at a small angle a quarter of the chord behind its leading edge: pivoted ahead of that
    it swings into the stream like a vane, pivoted behind it turns broadside."""
    (m1, f1, a1, s1), (m5, f5, a5, s5) = plate(0.1), plate(0.5)
    at = 0.1 + 0.4 * (-m1) / (m5 - m1)
    cl = f1[2] / (0.5 * 0.05 ** 2 * 16.0 * 24.0) / 0.1
    check("held, the moment about the pivot changes sign between a tenth and a half of the chord: the lift stands 0.22 to 0.32 of the chord from the leading edge",
          m1 < 0 < m5 and 0.22 < at < 0.32 and abs(s1) < 1e-4 and abs(s5) < 1e-4, f"moments {m1:+.3f} and {m5:+.3f}: at {at:.3f} of the chord; lift's slope {cl:.2f} a radian (Helmbold for this plate and its image: 3.36)")
    check("let go on the pivot ahead of it, it swings nose down towards the stream and no further than the stream", bool((np.diff(a1) < 0).all()) and -0.13 < a1[-1] < -0.03, f"turned {a1[-1]:+.3f} of the 0.100 it stood nose up")
    check("let go on the pivot behind it, it turns nose up, away from the stream, by more than a radian", bool((np.diff(a5[:8]) > 0).all()) and a5[-1] > 1.0, f"turned {a5[-1]:+.2f}")


def test_a_batch_brought_back_to_where_it_stood_goes_as_it_went():
    """`evaluate3.Kept`: a flight is flown twice from one state, told opposite things, and what differs between the two must be what it was told."""
    y, x = np.meshgrid(np.linspace(0, 24.0, 9), np.linspace(0, 16.0, 6), indexing="ij")
    X = np.stack([10.0 + x * np.cos(0.1), y + 0.5, 20.3 - x * np.sin(0.1)], -1)
    sh = m3.Sheet.plain(X, 1.0, 1.0, (100.0, 100.0, 50.0), fixed=np.ones(x.shape, int), closed=(True, False, False, False))
    B = m3.Batch([dict(tiles=(6, 5, 10))], [dict(sheets=[sh], kind="mirror-y", far=(0.05, 0.0, 0.0), at=(18.0, 0.0, 20.3))], nu=1.25e-4)
    P = np.asarray(B.b.get(B.P))[0]
    B.free(0, 2 * float(B.H[0].share * (P[m3.MS].sum() + P[m3.ME].sum())), held=e3.HOLD, axes=(1, 0, 1), turn=(0, 1, 0), inertia=(40.0, 40.0, 40.0))
    B.advance(120)
    B.read()
    K = e3.Kept(B)
    there = (np.array(B.stands()), np.array(B.going()), int(B.fl.steps))

    def on():
        B.advance(160)
        return np.array(B.stands()), np.array(B.going()), np.array(B.read(), float), int(B.fl.steps)
    one = on()
    K.back()
    back = (np.array(B.stands()), np.array(B.going()), int(B.fl.steps))
    two = on()
    moved = float(np.abs(one[1] - there[1]).max())
    check("brought back, the body stands and goes as it did and the step count is what it was", all(np.array_equal(u, v) for u, v in zip(there[:2], back[:2])) and there[2] == back[2], f"step {back[2]}")
    check("and run on again it does to the last bit what it did the first time, having moved meanwhile",
          moved > 1e-3 and all(np.array_equal(u, v) for u, v in zip(one[:3], two[:3])) and one[3] == two[3], f"moved {moved:.3f} cells; greatest difference {max(float(np.abs(u - v).max()) for u, v in zip(one[:3], two[:3])):.2e}")


def main() -> int:
    print("=" * 68)
    print("turn3: a body that is free to turn")
    print("=" * 68)
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            print(f"\n{name[5:].replace('_', ' ')}")
            f()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {FAILURES}")
        return 1
    print("turning-body checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
