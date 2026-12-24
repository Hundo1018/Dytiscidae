"""The card's side of `cross3.py`: `cross3.h` (surf3.h and flow3.h come with it) by NVRTC, launched as `flow3_cuda.Cuda` launches flow3.h's."""
from __future__ import annotations

from pathlib import Path

import torch

import flow3_cuda

HERE = Path(__file__).resolve().parent


class Cuda(flow3_cuda.Cuda):
    program = "cross3.h"

    def __init__(self, sheets=2, defines=()):
        super().__init__(0, source=(HERE / "cross3.h").read_text(), defines=("-DSEA=1", f"--include-path={HERE}", *defines), sheets=sheets)

    f32 = torch.float32

    def floats(self, a):
        """A ctypes array of structures as rows of 32-bit numbers: the copy the kernels read."""
        return self.up(a).view(torch.float32).view(len(a), -1)

    @staticmethod
    def address(a):
        return a.data_ptr()

    def call(self, name, *a):
        if name == "sea":                                           # a block a tile, a thread a node
            n, L, Y, S, far, grav, wb, sums, D = a
            self.launch("g_sea", D * L.nt, 256, n, L, self.up(Y), S, far, grav, wb, sums)
        elif name == "scan":
            L, S, D = a
            for part in (0, 1):
                self.launch("g_scan", -(-D * L.nt // 128), 128, part, L, S, D)
        elif name == "rest":
            sums, grav, rest, D = a
            self.launch("g_rest", -(-D // 128), 128, sums, grav, rest, D)
        elif name == "seago":
            D, bodies, wb = a
            self.launch("g_seago", -(-D // 128), 128, D, bodies, wb)
        elif name == "searide":
            L, Y, air, q, bodies, wb, bm, bn, nb, sn, out, bout, last, sums, grav, keep, told, D = a
            self.launch("g_searide", D, 128, L, self.up(Y), air, q, bodies, wb, bm, bn, nb, sn, out, bout, last, sums, grav, keep, told)
        elif name == "mix":
            part, L, S, grav, air, mix, D = a
            self.launch("g_mix", D * L.nt, 256, part, L, S, grav, air, mix)
        elif name == "meet":
            L, Y, S, mix, H, Ss, mk, now, stride, wet, bodies, bm, bnow, bn, nb, D = a
            self.launch("g_meet", self.sheets * D, 256, L, self.up(Y), S, mix, self.up(H), Ss, mk, now, stride, wet)
            self.launch("g_meetb", D, 128, L, self.up(Y), S, mix, bodies, bm, bnow, bn, nb)
        elif name == "bodies":                                      # all of a body's markers read the air before any gives
            air, L, Y, D, bodies, bm, bn, nb, bj, bout = a
            for give in (0, 1):
                self.launch("g_body", D, 128, L, self.up(Y), air, bodies, bm, bn, nb, bj, bout, give)
        else:
            super().call(name, *a)
