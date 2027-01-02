"""The GPU side of `flow3.py`: `flow3.h` compiled by NVRTC and launched through the driver; memory is torch's.

Nothing beyond PyTorch is needed: its wheels bring NVRTC, and the driver brings libcuda.  Every kernel goes to torch's default
stream, or in a `lane` to that thread's own, so tensors read after a launch are what the launch wrote.
"""
from __future__ import annotations

import contextlib
import ctypes as ct
import glob
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def _nvrtc():
    sp = Path(torch.__file__).resolve().parents[1]
    for pat in (str(sp / "nvidia" / "cuda_nvrtc" / "lib" / "libnvrtc.so*"), str(sp / "torch" / "lib" / "libnvrtc*.so*"), "/usr/local/cuda/lib64/libnvrtc.so*"):
        for f in sorted(glob.glob(pat)):
            if "builtins" not in f and "alt" not in f:
                return ct.CDLL(f)
    raise OSError("no libnvrtc beside this torch")


class Cuda:
    name = "cuda"
    program = "flow3.h"                                             # the name the compiler is given the source under.  It has to be the source's own: a file that the source
                                                                    # takes in under that name is taken for the source itself, and is not read (cross3.h under "flow3.h", 2026-12-24)

    def __init__(self, pack=0, source=None, defines=(), keep=False, sheets=2):
        self.sheets, defines = sheets, (*defines, f"-DSHEETS={sheets}")
        self.defines = tuple(defines)                               # as `flow3.Cpu` has it
        from flow3 import OVER                                     # (flow3 loads this module only when a card is asked for)
        self.over = next((float(d.split("=")[1].rstrip("f")) for d in defines if d.startswith("-DOVER=")), OVER)    # as `flow3.Cpu` has it: the recorder of observe3.py reads it
        torch.cuda.init()
        torch.zeros(1, device="cuda")                              # makes torch's context the current one
        self.cu, self.pack, self.fn, self.uploads, self.clock, self.at = ct.CDLL("libcuda.so.1"), pack, {}, {}, None, threading.local()
        self.clock_every, self.launched = 1, {}                    # of each kernel's launches every so many are timed while `clock` is a list (a long run would keep millions of events)
        self.idle = []                                             # streams of lanes that have ended (each keeps its own store of memory)
        src = (source or (HERE / "flow3.h").read_text()).encode()
        rtc, prog = _nvrtc(), ct.c_void_p()
        major, minor = torch.cuda.get_device_capability()
        opts = [f"--gpu-architecture=compute_{major}{minor}", "--std=c++17", "--use_fast_math", f"-DPACK={pack}", *defines]
        arr = (ct.c_char_p * len(opts))(*[o.encode() for o in opts])
        assert rtc.nvrtcCreateProgram(ct.byref(prog), src, self.program.encode(), 0, None, None) == 0
        t = time.time()
        rc = rtc.nvrtcCompileProgram(prog, len(opts), arr)
        n = ct.c_size_t()
        rtc.nvrtcGetProgramLogSize(prog, ct.byref(n))
        log = ct.create_string_buffer(n.value)
        rtc.nvrtcGetProgramLog(prog, log)
        if rc:
            raise RuntimeError(log.value.decode()[:6000])
        self.log, self.compile_s = log.value.decode(), time.time() - t
        rtc.nvrtcGetPTXSize(prog, ct.byref(n))
        ptx = ct.create_string_buffer(n.value)
        rtc.nvrtcGetPTX(prog, ptx)
        self.mod = ct.c_void_p()
        self._ok(self.cu.cuModuleLoadData(ct.byref(self.mod), ptx), "cuModuleLoadData")
        self.tile_bytes = (24 if pack else 40) * 256

    def _ok(self, rc, what):
        if rc:
            s = ct.c_char_p()
            self.cu.cuGetErrorString(rc, ct.byref(s))
            raise RuntimeError(f"{what}: {rc} {s.value}")

    @contextlib.contextmanager
    def lane(self):
        """What this thread launches from here on goes to a stream of its own.  A batch's sheets keep a few of the card's processors busy for a
        third of each step; batches in other threads use the rest meanwhile."""
        s = self.idle.pop() if self.idle else torch.cuda.Stream()
        self.at.stream = s.cuda_stream
        try:
            with torch.cuda.stream(s):
                yield
                s.synchronize()
        finally:
            self.at.stream = None
            self.idle.append(s)

    def launch(self, name, grid, block, *args, shared=0):
        """``args``: tensors (their address), ctypes structures and numbers (their value), ints (32 bits), floats (32 bits)."""
        if name not in self.fn:
            f = ct.c_void_p()
            self._ok(self.cu.cuModuleGetFunction(ct.byref(f), self.mod, name.encode()), name)
            self.fn[name] = f
        vals = []
        for a in args:
            vals.append(ct.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else ct.c_void_p(0) if a is None else a if isinstance(a, (ct.Structure, ct._SimpleCData)) else ct.c_float(a) if isinstance(a, float) else ct.c_int(int(a)))
        ptr = (ct.c_void_p * len(vals))(*[ct.cast(ct.pointer(v), ct.c_void_p) for v in vals])
        timed = self.clock is not None
        if timed:
            n = self.launched[name] = self.launched.get(name, 0) + 1
            timed = n % self.clock_every == 0
        if timed:
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
        self._ok(self.cu.cuLaunchKernel(self.fn[name], int(grid), 1, 1, int(block), 1, 1, int(shared), ct.c_void_p(getattr(self.at, "stream", None)), ptr, None), "launch " + name)
        if timed:
            e1.record()
            self.clock.append((name, e0, e1))

    def timed(self):
        """{kernel: (launches, milliseconds)} since `clock` was set to a list (which slows nothing but the driver's queue).  With `clock_every`
        above one, every so many launches of each kernel were timed, and both numbers are those times as many: an estimate."""
        torch.cuda.synchronize()
        out = {}
        for name, a, b in self.clock:
            k, ms = out.get(name, (0, 0.0))
            out[name] = (k + self.clock_every, ms + self.clock_every * a.elapsed_time(b))
        self.clock, self.launched = [], {}
        return out

    # ---- what `flow3.Fluid` asks of a backend
    @staticmethod
    def zeros(shape, dtype):
        return torch.zeros(shape, dtype=getattr(torch, np.dtype(dtype).name), device="cuda")

    @staticmethod
    def get(a):
        return a.cpu().numpy()

    @staticmethod
    def put(a, v):
        a.copy_(torch.as_tensor(np.asarray(v)).to(a.dtype))

    def up(self, a):
        """A ctypes array (the images of a level) on the card, once."""
        if id(a) not in self.uploads:
            self.uploads[id(a)] = (torch.frombuffer(bytearray(bytes(a)), dtype=torch.uint8).cuda(), a)
        return self.uploads[id(a)][0]

    def call(self, name, *a):
        if name == "step":
            src, dst, L, Y, far, designs, r0, r1, w, n = a
            self.launch("g_step", designs * L.nt, 256, src, dst, L, self.up(Y), far, r0, r1, w, n)
        elif name == "shells":
            buf, L, Y, designs, H, P, S0, S1, mk, stride, js, xs, ns, E, far, bodies, bm, bn, bstride, bj, t, out, bout, sn, pre = a
            Y, H = self.up(Y), self.up(H)
            self.launch("g_shells", self.sheets * designs, 256, L, Y, buf, H, P, S0, S1, mk, stride, js, xs, ns, E, far, bodies, t, out, sn, pre)
            if buf is not None:
                self.launch("g_give", self.sheets * designs * 12, 128, L, Y, buf, H, mk, stride, js, xs, out, 12)
                self.launch("g_body", designs, 128, L, Y, buf, bodies, bm, bn, bstride, bj, bout, 0)
                self.launch("g_body", designs, 128, L, Y, buf, bodies, bm, bn, bstride, bj, bout, 1)
        elif name == "free":
            self.launch("g_free", -(-a[0] // 128), 128, *a)
        elif name == "ride":
            buf, L, Y, designs, q, bodies, bm, bn, bstride, sn, out, bout, last, far = a
            self.launch("g_ride", designs, 128, L, self.up(Y), buf, q, bodies, bm, bn, bstride, sn, out, bout, last, far)
        elif name == "rim":
            out, cb, F, C, Yf, Yc, far, v, n, off, designs = a
            self.launch("g_rim", n * designs, 64, out, cb, F, C, self.up(Yf), self.up(Yc), far, v, n, off[0], off[1], off[2])
        elif name == "restrict":
            cb, fb, F, C, Yf, far, v, n, off, designs = a
            self.launch("g_restrict", n * designs, 256, cb, fb, F, C, self.up(Yf), far, v, n, off[0], off[1], off[2])
        else:
            raise KeyError(name)
