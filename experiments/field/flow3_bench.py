"""How fast `flow3.h` is on the card, and that it computes there what it computes on this machine.

    python experiments/field/flow3_bench.py fluid [designs] [tiles x] [tiles y] [tiles z]
    python experiments/field/flow3_bench.py coupled [designs ...]      # wings that flap in nested boxes
    python experiments/field/flow3_bench.py same OUT.npz [OTHER.npz]   # a flapping sheet's course, to be laid beside the other machine's (and is, if that is given)

Prints node updates a second, the share of the memory's own speed (measured first) that they take, the time by kernel, and the
decay of a Taylor-Green vortex against its known rate.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flow3 as f                                                  # noqa: E402
import machine3 as m                                               # noqa: E402


def vortex(N, U=0.05):
    k = 2 * np.pi / N
    z, y, x = np.meshgrid(*[np.arange(N)] * 3, indexing="ij")
    s = np.zeros((N, N, N, 10), np.float32)
    s[..., 1], s[..., 2] = U * np.cos(k * x) * np.sin(k * y), -U * np.sin(k * x) * np.cos(k * y)
    s[..., 0] = -3 * U * U / 4 * (np.cos(2 * k * x) + np.cos(2 * k * y))
    return s, k


def viscosity(backend, N=32, nu=0.01, steps=400):
    F = f.Fluid([dict(tiles=(N // 8, N // 8, N // 4))], nu=nu, smag=0.0, kinds="periodic", backend=backend, sponge=0)
    s, k = vortex(N)
    F.set(0, s)
    e = []
    for n in range(steps):
        F.advance()
        if n + 1 in (steps // 2, steps):
            e.append(np.sqrt((F.state()[..., 1:3] ** 2).mean()))
    return -np.log(e[1] / e[0]) / (2 * k * k * (steps - steps // 2)), F.state()


def memory_speed():
    import torch
    n = 1 << 29
    a, c = torch.ones(n, device="cuda"), torch.empty(n, device="cuda")
    torch.neg(a, out=c)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        torch.neg(a, out=c)
    torch.cuda.synchronize()
    return 20 * 8 * n / (time.perf_counter() - t)


def speed(backend, designs, tiles, steps=200):
    import torch
    F = f.Fluid([dict(tiles=tiles)], designs=designs, nu=0.002, kinds="open", backend=backend)
    for _ in range(20):
        F.advance()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(steps):
        F.advance()
    torch.cuda.synchronize()
    t = time.perf_counter() - t
    return F.cells() * steps / t, 1e3 * t / steps


def sheet(Rl=30.0, W=14.0, n=(11, 6), at=(17.0, 9.0, 24.3), amp=1.2, twist=0.5, T=600.0, fixed=0, **k):
    """A plain wing that bends up and down and twists, for the checks."""
    y, x = np.meshgrid(np.linspace(0, Rl, n[0]), np.linspace(0, W, n[1]), indexing="ij")
    fx = np.zeros(n, bool)
    fx[:fixed] = True
    return m.Sheet.plain(np.stack([x + at[0], y + at[1], 0 * x + at[2]], -1), bend=amp, twist=twist, period=T, fixed=fx, **dict(dict(mass=25.0, D=(1200.0, 240.0, 200.0)), **k))


def same(backend, steps=300):
    """A free sheet that flaps in a closed box: its places, and what it gave the fluid."""
    B = m.Batch([dict(tiles=(6, 6, 12), nodes=(48, 48, 48))], [dict(sheets=[sheet(mass=q, D=d)], kind="periodic") for q, d in ((25.0, (1200., 240., 200.)), (0.03, (56., 11., 9.)))], nu=0.01, sponge=0, backend=backend)
    out = []
    for _ in range(steps // 50):
        B.advance(50)
        out.append(np.concatenate([np.concatenate([B.places(d)[0].reshape(-1), B.read(False)[d, 0, 3:10]]) for d in range(2)]))
    N = m.Batch(LEVELS, machines(2), nu=0.002, backend=backend)       # and a machine with a body, in nested boxes with a mirror
    N.t[...] = 700.0                                                  # in the middle of its beat
    N.advance(60)
    r = N.read(False)[1]
    return dict(free=np.array(out), nested=np.concatenate([N.places(1)[0].reshape(-1), r[0, 3:10], r[-1, 3:10]]), fine=N.fl.state(0, 1)[::4, ::4, ::4], coarse=N.fl.state(1, 1)[::4, ::4, ::4])


def tell_same(a, b, places=1e-3, others=1e-3):
    """`same` on two machines, side by side: how far the sheets' points stand apart at most (cells), and by how much of the largest what they
    gave the fluid and the fluid itself differ.  Returns how many of the two bars are missed."""
    n = dict(free=11 * 6 * 3, nested=17 * 7 * 3)                    # numbers of a sheet's places; seven readings follow each
    far, rel = 0.0, 0.0
    for k in ("free", "nested"):
        x, y = np.asarray(a[k], float).reshape(-1), np.asarray(b[k], float).reshape(-1)
        at = np.arange(len(x)) % (n[k] + 7) < n[k] if k == "free" else np.arange(len(x)) < n[k]
        far = max(far, float(np.abs(x - y)[at].max()))
        rel = max(rel, float(np.abs(x - y)[~at].max() / np.abs(x)[~at].max()))
    for k in ("fine", "coarse"):
        x, y = np.asarray(a[k], float), np.asarray(b[k], float)
        rel = max(rel, float(np.abs(x - y).max() / np.abs(x).max()))
    print(f"the two machines side by side: the sheets' points stand {far:.1e} cells apart at most ({'met' if far <= places else 'MISSED'}: {places:.0e}); what they gave the fluid and the fluid itself differ by {rel:.1e} of the largest ({'met' if rel <= others else 'MISSED'}: {others:.0e})")
    return int(far > places) + int(rel > others)


def machines(designs, R=48.0):
    """A pair of wings (one and its mirror image) in two nested boxes, as many times as asked."""
    c = 0.36 * R
    s = sheet(R, c, (17, 7), (40.0 - c / 2, 5.0, 40.3), T=1800.0, amp=1.0, twist=0.5, fixed=2)
    body = m.ellipsoid_marks((16, 5, 5), keep=lambda x, y, z: y > 0)
    return [dict(sheets=[s], body=body, at=(40.0, 0.0, 40.3), kind="mirror-y") for _ in range(designs)]


LEVELS = [dict(tiles=(10, 8, 20), at=(20, 0, 20)), dict(tiles=(10, 8, 20))]


def coupled(backend, designs, steps=60):
    import torch
    B = m.Batch(LEVELS, machines(designs), nu=0.002, backend=backend)
    B.advance(20)
    backend.clock = None
    torch.cuda.synchronize()
    t = time.perf_counter()
    B.advance(steps)
    torch.cuda.synchronize()
    t = time.perf_counter() - t
    n = 2 ** (len(LEVELS) - 1)
    r = B.read()
    backend.clock = []
    B.advance(20)
    by = {k: v[1] / 20 / n for k, v in backend.timed().items()}
    backend.clock = None
    return dict(designs=designs, rate=B.fl.cells() * n * steps / t, ms=1e3 * t / steps / n, nodes=B.fl.cells() / designs, solver=r[0, 0, 10] / ((20 + steps) * n), by=by)


if __name__ == "__main__":
    what, *arg = sys.argv[1:] or ["fluid"]
    if what == "same":
        b = f.backend(1)
        r = same(b)
        np.savez(arg[0], **r)
        print(b.name, arg[0])
        sys.exit(tell_same(np.load(arg[1]), r) if len(arg) > 1 else 0)
    import torch
    from flow3_cuda import Cuda
    mem = memory_speed()
    print(torch.cuda.get_device_name(0), f"copies {mem / 1e9:.0f} GB/s", flush=True)
    if what == "fluid":
        D, *T = [int(v) for v in arg] + [24, 16, 8, 22][len(arg):]
        for pack in (1, 0):
            b = Cuda(pack)
            nu, _ = viscosity(b)
            v, ms = speed(b, D, tuple(T))
            by = 48 if pack else 80
            print(f"pack {pack}: compiled in {b.compile_s:.1f} s; viscosity 0.01 -> {nu:.6f}; {v / 1e9:.2f} G node updates/s ({ms:.2f} ms a step of {D} x {T[0] * 8} x {T[1] * 8} x {T[2] * 4}); "
                  f"at {by} bytes each that is {v * by / mem:.0%} of the memory's speed", flush=True)
    else:
        b = Cuda(1)
        print(f"compiled in {b.compile_s:.1f} s", flush=True)
        for D in [int(v) for v in arg] or [24, 96]:
            r = coupled(b, D)
            print(f"{D} machines of {r['nodes'] / 1e3:.0f} k node updates a step: {r['rate'] / 1e9:.2f} G node updates/s, {r['ms']:.3f} ms a fine step, {r['solver']:.0f} solver steps; ms by kernel "
                  + ", ".join(f"{k} {v:.3f}" for k, v in r["by"].items()), flush=True)
