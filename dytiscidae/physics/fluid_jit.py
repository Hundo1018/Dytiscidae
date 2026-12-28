"""Compiled mirrors of `fluid`'s per-strip arithmetic (numba).

`fluid.FluidSolver.apply` spends a step in about a thousand small numpy calls
over 100-200 strips; a flapper rollout of 40 s is 400,000 such steps
(experiments/flapper/PREREG_P0_fastpath.md: 91% of a rollout).  The kernels
here do the same arithmetic in one loop over the strips.  They are on where
numba is installed (since 2026-12-19; ``DYTISCIDAE_FLUID_JIT=0`` or
`fluid.use_compiled(False)` turns them off); the numpy functions stay the reference, and
`tests/test_fluid_jit.py` holds the two together.

Contract.  Every expression is written in the order numpy evaluates it,
including the orders that are not left to right:

* ``np.einsum`` over three terms sums ``(p0 + p2) + p1`` (its two-lane inner
  loop) and adds the result to a zeroed output (`_dot`);
* a one-dimensional ``sum`` / ``mean`` is numpy's pairwise sum (`_pw`), a sum
  along the short axis of an (n, 3) array is left to right;
* ``np.add.at`` runs in strip order, one pass per call;
* ``np.maximum`` / ``np.minimum`` / ``np.clip`` keep a NaN (`_mx`, `_mn`,
  `_clip`);
* a three-term BLAS ``dot`` (`InducedFlow.update`) sums left to right.

Four things are computed once where numpy computes them again, each exact:
``pow(x, 1)`` and ``pow(x, 0)`` of the viscosity blend for a strip wholly in
one medium, the skin friction at the table's end Reynolds numbers, the stall
weight the table read has already formed (`_table_one`'s ``w_still``), and
``chord**3`` / ``chord**4`` while a strip's chord has not changed.  The body
velocities are MuJoCo's ``mj_objectVelocity`` written out from ``cvel``.

The transcendental functions are libm's here and numpy's own there.  On the
machine this was written on (2026-11-28: numpy 2.5.1 without AVX-512, MuJoCo
3.15.0, numba 0.68.1) the two agree to the bit, and so do a whole `apply` and
a 14 s rollout of 140,000 steps (`tests/test_fluid_jit.py` prints how many of
its comparisons were bit-identical).  Where numpy dispatches to another
implementation, or MuJoCo or BLAS is built to fuse multiply-adds, a value can
differ in the last place; the suite's bound is 1e-9 relative.

What `_apply` does not do, and `fluid.FluidSolver._compiled_ready` therefore
sends to the numpy path: a medium with waves or of another class,
``record_state``, an unknown ``stall_law`` or ``cop_law``, a section that is
not a `SectionPolar`, panels that are not float64.  What stays in Python on
both paths: the writes into the model and data.  `_project` is
`ImplicitAeroDamping.projected` (2026-12-23); its sums run in a loop's order
and not BLAS's, so it agrees to rounding and not to the bit.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from . import thin_plate_tables as T

_LOGRE = np.log(T.RE_NODES)
_RE0, _RE1 = float(T.RE_NODES[0]), float(T.RE_NODES[-1])
_ALPHA0, _STEP, _CAMBER = float(T.ALPHA0), float(T.STEP), float(T.CAMBER)
_CL, _CD, _LO, _TOP = (np.ascontiguousarray(a, dtype=np.float64) for a in (T.CL, T.CD, T.LO, T.TOP))
#: The thin-plate table and its scalars, in the order the kernels take them.
_TAB = (_LOGRE, _CL, _CD, _LO, _TOP, _ALPHA0, _STEP, _CAMBER, _RE0, _RE1)
_LEGACY_STALL = float(np.radians(11.0))
_QUARTER_PI = 0.25 * np.pi
_HALF_PI = np.pi / 2
_RAD2DEG = 180.0 / np.pi

_JIT = dict(cache=True, error_model="numpy")

# Indices into the constants vector `fluid._jit_constants` builds.
(K_PLATE_BY, K_SEP, K_CN_PLATE, K_CN_LEV, K_PLATE_SEP, K_CAMBER_RE0, K_CAMBER_RE1, K_CAMBER_LIFT0,
 K_CAMBER_LIFT1, K_CLMAX0, K_CLMAX1, K_CAP0, K_CAP1, K_CAP_RE0, K_CAP_RE1, K_DROP0, K_DROP1, K_DROP2,
 K_WAG_A1, K_WAG_A2, K_WAG_B1, K_WAG_B2, K_TRAVEL0, K_TRAVEL1, K_ROSSBY0, K_ROSSBY1, K_INFLOW_AR,
 K_CD_CROSS, K_GRAVITY, K_N) = range(30)


# ------------------------------------------------------------------ numpy's
# elementwise and reduction semantics, as scalars


@njit(**_JIT)
def _mx(a, b):
    """``np.maximum``."""
    return a if (a >= b or a != a) else b


@njit(**_JIT)
def _mn(a, b):
    """``np.minimum``."""
    return a if (a <= b or a != a) else b


@njit(**_JIT)
def _clip(x, lo, hi):
    """``np.clip``."""
    if x != x:
        return x
    t = x if x > lo else lo
    if t != t:
        return t
    return t if t < hi else hi


@njit(**_JIT)
def _dot(a0, a1, a2, b0, b1, b2):
    """``np.einsum('ni,ni->n')`` for one row: its order of the three terms."""
    return ((a0 * b0 + a2 * b2) + a1 * b1) + 0.0


@njit(**_JIT)
def _norm(a0, a1, a2):
    """``np.linalg.norm(axis=1)`` for one row."""
    return math.sqrt((a0 * a0 + a1 * a1) + a2 * a2)


@njit(**_JIT)
def _pw_block(a, lo, n):
    if n < 8:
        res = -0.0
        for i in range(n):
            res += a[lo + i]
        return res
    r0, r1, r2, r3 = a[lo], a[lo + 1], a[lo + 2], a[lo + 3]
    r4, r5, r6, r7 = a[lo + 4], a[lo + 5], a[lo + 6], a[lo + 7]
    i = 8
    stop = n - (n % 8)
    while i < stop:
        r0 += a[lo + i]
        r1 += a[lo + i + 1]
        r2 += a[lo + i + 2]
        r3 += a[lo + i + 3]
        r4 += a[lo + i + 4]
        r5 += a[lo + i + 5]
        r6 += a[lo + i + 6]
        r7 += a[lo + i + 7]
        i += 8
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while i < n:
        res += a[lo + i]
        i += 1
    return res


@njit(**_JIT)
def _pw(a, lo, n):
    """numpy's pairwise sum of ``a[lo:lo + n]`` (``a.sum()`` of a 1-D array)."""
    if n <= 128:
        return _pw_block(a, lo, n)
    # numpy halves (to a multiple of 8) down to blocks of 128; a stack of the
    # right halves stands in for its recursion, the sums combined in its order
    lo_s = np.empty(64, np.int64)
    n_s = np.empty(64, np.int64)
    val = np.empty(64)
    state = np.empty(64, np.int64)          # 0: to split, 1: left done
    top = 0
    lo_s[0], n_s[0], state[0] = lo, n, 0
    res = 0.0
    while top >= 0:
        if n_s[top] <= 128:
            res = _pw_block(a, lo_s[top], n_s[top])
            top -= 1
        elif state[top] == 0:
            n2 = n_s[top] // 2
            n2 -= n2 % 8
            state[top] = 1
            lo_s[top + 1], n_s[top + 1], state[top + 1] = lo_s[top], n2, 0
            top += 1
            continue
        elif state[top] == 1:
            val[top] = res
            n2 = n_s[top] // 2
            n2 -= n2 % 8
            state[top] = 2
            lo_s[top + 1], n_s[top + 1], state[top + 1] = lo_s[top] + n2, n_s[top] - n2, 0
            top += 1
            continue
        else:
            res = val[top] + res
            top -= 1
    return res


@njit(**_JIT)
def _amax(a, n):
    """``a.max()``: a NaN anywhere is the result."""
    m = a[0]
    for i in range(1, n):
        v = a[i]
        if v != v:
            return v
        if v > m:
            m = v
    return m


@njit(**_JIT)
def _interp(x, xp, fp, n):
    """``np.interp(x, xp[:n], fp[:n])`` for one ``x``."""
    if x != x:
        return x
    if x > xp[n - 1]:
        return fp[n - 1]
    if x < xp[0]:
        return fp[0]
    j = 0
    while j + 1 < n and xp[j + 1] <= x:
        j += 1
    if j == n - 1 or xp[j] == x:
        return fp[j]
    slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j])
    r = slope * (x - xp[j]) + fp[j]
    if r != r:
        r = slope * (x - xp[j + 1]) + fp[j + 1]
        if r != r and fp[j] == fp[j + 1]:
            r = fp[j]
    return r


# ------------------------------------------------------------ coefficients


@njit(**_JIT)
def _skin(re):
    """`fluid.skin_friction_cd`."""
    re = _mx(re, 1.0)
    lam = 1.328 / math.sqrt(re)
    turb = 0.074 / math.pow(re, 0.2)
    w = 1.0 / (1.0 + math.exp(-(math.log10(re) - 5.7) * 4.0))
    return 2.0 * ((1.0 - w) * lam + w * turb)


@njit(**_JIT)
def _smooth(t):
    """`fluid._smoothstep`."""
    t = _clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@njit(**_JIT)
def _bracket(lg, logre, nre):
    """Where ``lg = log(max(re, 1))`` falls among a table's Reynolds numbers:
    ``(j, t)``, as `fluid._thin_plate` and `SectionPolar._at` form them."""
    x = _clip(lg, logre[0], logre[nre - 1])
    j = 0                                           # searchsorted(logre, x) - 1, clipped
    while j < nre and logre[j] < x:
        j += 1
    j = min(max(j - 1, 0), nre - 2)
    return j, (x - logre[j]) / (logre[j + 1] - logre[j])


@njit(**_JIT)
def _thin(s, alpha, alpha_e, j, t, CL, CD, LO, TOP, alpha0, step, plate_by, sep):
    """`fluid._thin_plate` for one strip, its Reynolds bracket given."""
    ncol = CL.shape[2]
    u = _clip((alpha_e - alpha0) / step, 0.0, ncol - 1.0)
    k = min(int(u), ncol - 2)
    f = u - k
    cl = (1.0 - t) * ((1.0 - f) * CL[s, j, k] + f * CL[s, j, k + 1]) \
        + t * ((1.0 - f) * CL[s, j + 1, k] + f * CL[s, j + 1, k + 1])
    cd = (1.0 - t) * ((1.0 - f) * CD[s, j, k] + f * CD[s, j, k + 1]) \
        + t * ((1.0 - f) * CD[s, j + 1, k] + f * CD[s, j + 1, k + 1])
    lo = (1.0 - t) * LO[s, j] + t * LO[s, j + 1]
    top = (1.0 - t) * TOP[s, j] + t * TOP[s, j + 1]
    w = _mx(_smooth((alpha - top) / (plate_by - top)), _smooth((lo - alpha) / sep))
    return cl, cd, w


@njit(**_JIT)
def _table_one(alpha, re, ar, lev, alpha_e, camber, logre, CL, CD, LO, TOP,
               alpha0, step, camber_ref, re0, re1, plate_by, sep, cn_plate, cn_lev, sk0, sk1):
    """`fluid.table_coefficients` for one strip: ``(cl, cd, w, w_still)``.
    ``sk0`` and ``sk1`` are `_skin` at the table's two end Reynolds numbers
    (the same value for every strip beyond them).  ``w_still`` is ``w``
    without the vortex, which is what the same call returns for ``lev = 0``:
    `fluid._stall`'s weight under the table law."""
    lv = _clip(lev, 0.0, 1.0)
    up = -1.0 if camber < 0.0 else 1.0
    share = _mn(abs(camber) / camber_ref, 1.0)
    a, e = up * alpha, up * alpha_e
    side = -1.0 if a < 0.0 else 1.0
    j, t = _bracket(math.log(_mx(re, 1.0)), logre, logre.shape[0])
    cl0, cd0, w0 = _thin(0, side * a, side * e, j, t, CL, CD, LO, TOP, alpha0, step, plate_by, sep)
    cl1, cd1, w1 = _thin(1, a, e, j, t, CL, CD, LO, TOP, alpha0, step, plate_by, sep)
    w_still = (1.0 - share) * (w0 + (1.0 - w0) * 0.0) + share * (w1 + (1.0 - w1) * 0.0)
    arm = _mx(ar, 0.5)
    k = 1.0 / (1.0 + 2.0 / arm)
    cn = cn_plate + (cn_lev - cn_plate) * lv
    sa, ca = math.sin(a), math.cos(a)
    cf = _skin(re)
    if re != re:
        off = cf - _skin(re)
    elif re > re1:
        off = cf - sk1
    elif re > re0:
        off = cf - cf
    else:
        off = cf - sk0
    w0 = w0 + (1.0 - w0) * lv
    w1 = w1 + (1.0 - w1) * lv
    cl_a = (1.0 - w0) * k * side * cl0 + w0 * cn * sa * ca
    cl_b = (1.0 - w1) * k * cl1 + w1 * cn * sa * ca
    cd_a = (1.0 - w0) * (cd0 + off) + w0 * (cf + cn * sa * sa)
    cd_b = (1.0 - w1) * (cd1 + off) + w1 * (cf + cn * sa * sa)
    cl = up * ((1.0 - share) * cl_a + share * cl_b)
    cd = (1.0 - share) * cd_a + share * cd_b + cl * cl / (math.pi * 0.75 * arm)
    return cl, cd, (1.0 - share) * w0 + share * w1, w_still


@njit(**_JIT)
def _table_coefficients(alpha, re, ar, lev, alpha_e, camber, logre, CL, CD, LO, TOP,
                        alpha0, step, camber_ref, re0, re1, plate_by, sep, cn_plate, cn_lev):
    n = alpha.shape[0]
    cl_o, cd_o, w_o = np.empty(n), np.empty(n), np.empty(n)
    sk0, sk1 = _skin(re0), _skin(re1)
    for i in range(n):
        cl_o[i], cd_o[i], w_o[i], _ = _table_one(
            alpha[i], re[i], ar[i], lev[i], alpha_e[i], camber[i], logre, CL, CD, LO, TOP,
            alpha0, step, camber_ref, re0, re1, plate_by, sep, cn_plate, cn_lev, sk0, sk1)
    return cl_o, cd_o, w_o


def _vec(x, n):
    """``x`` as a float vector of length ``n`` (a scalar is repeated)."""
    x = np.asarray(x, dtype=np.float64)
    return np.ascontiguousarray(x) if x.shape == (n,) else np.full(n, float(x))


def table_coefficients(alpha, re, ar, lev, alpha_e, camber, plate_by, sep, cn_plate, cn_lev):
    """`fluid.table_coefficients` for one-dimensional ``alpha``."""
    n = alpha.shape[0]
    alpha = np.ascontiguousarray(alpha, dtype=np.float64)
    return _table_coefficients(alpha, _vec(re, n), _vec(ar, n), _vec(lev, n),
                               alpha if alpha_e is None else _vec(alpha_e, n), _vec(camber, n),
                               _LOGRE, _CL, _CD, _LO, _TOP, _ALPHA0, _STEP, _CAMBER, _RE0, _RE1,
                               plate_by, sep, cn_plate, cn_lev)


@njit(**_JIT)
def _log_ramp(re, lo, hi):
    """`fluid._log_ramp`."""
    return _clip((math.log10(_mx(re, 1.0)) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)), 0.0, 1.0)


@njit(**_JIT)
def _plate_limit(alpha, re, camber, K):
    """`fluid.plate_lift_limit`: ``(clmax, plateau)``."""
    f = abs(camber) if alpha * camber >= 0.0 else 0.0
    cap = K[K_CAP0] + (K[K_CAP1] - K[K_CAP0]) * _log_ramp(re, K[K_CAP_RE0], K[K_CAP_RE1])
    clmax = _mn(K[K_CLMAX0] + K[K_CLMAX1] * f, _mx(cap, K[K_CLMAX0]))
    return clmax, clmax - _mn(K[K_DROP0] + K[K_DROP1] * f, K[K_DROP2])


@njit(**_JIT)
def _stall_w(alpha, re, camber, ar, law, K, logre, CL, CD, LO, TOP, alpha0, step, camber_ref, re0, re1):
    """The weight ``w`` of `fluid._stall` (law 0 table, 1 legacy, 2 plate)."""
    if law == 0:
        return _table_one(alpha, re, 1e12, 0.0, alpha, camber, logre, CL, CD, LO, TOP, alpha0, step,
                          camber_ref, re0, re1, K[K_PLATE_BY], K[K_SEP], K[K_CN_PLATE], K[K_CN_LEV],
                          _skin(re0), _skin(re1))[2]
    if law == 1:
        alpha_stall = _LEGACY_STALL * _clip(0.55 + 0.45 * math.log10(_mx(re, 10.0)) / 5.0, 0.5, 1.0)
        t = _clip((abs(alpha) - alpha_stall) / K[K_SEP], 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)
    slope = 2.0 * math.pi / (1.0 + 2.0 / _mx(ar, 0.5))
    clmax, _ = _plate_limit(alpha, re, camber, K)
    alpha_stall = clmax / slope
    t = _clip((abs(alpha) - alpha_stall) / K[K_PLATE_SEP], 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@njit(**_JIT)
def _separated(alpha, re, ar, lev, camber, law, K, logre, CL, CD, LO, TOP, alpha0, step, camber_ref, re0, re1):
    """`fluid._separated`: ``(w, |cl_sep|)``."""
    cn = K[K_CN_PLATE] + (K[K_CN_LEV] - K[K_CN_PLATE]) * lev
    a = abs(alpha)
    plate = cn * math.sin(a) * math.cos(a)
    t = _stall_w(alpha, re, camber, ar, law, K, logre, CL, CD, LO, TOP, alpha0, step, camber_ref, re0, re1)
    if law != 1:
        _, plateau = _plate_limit(alpha, re, camber, K)
        if a < _QUARTER_PI:
            plate = _mx(plate, (1.0 - lev) * t * plateau)
    return t + (1.0 - t) * lev, plate


@njit(**_JIT)
def _lift(alpha, re, ar, lev, alpha_e, camber, law, K, logre, CL, CD, LO, TOP, alpha0, step, camber_ref,
          re0, re1):
    """`fluid.lift_coefficient` for one strip."""
    lev = _clip(lev, 0.0, 1.0)
    cl_alpha = 2.0 * math.pi / (1.0 + 2.0 / _mx(ar, 0.5))
    cl_att = cl_alpha * alpha_e
    w, sep = _separated(alpha, re, ar, lev, camber, law, K, logre, CL, CD, LO, TOP, alpha0, step,
                        camber_ref, re0, re1)
    if law == 1:
        return (1.0 - w) * cl_att + w * (K[K_CN_PLATE] + (K[K_CN_LEV] - K[K_CN_PLATE]) * lev) \
            * math.sin(alpha) * math.cos(alpha)
    return (1.0 - w) * cl_att + w * np.sign(alpha) * sep


@njit(**_JIT)
def _drag(alpha, re, ar, cl, lev, camber, law, K, logre, CL, CD, LO, TOP, alpha0, step, camber_ref, re0, re1):
    """`fluid.drag_coefficient` for one strip."""
    lev = _clip(lev, 0.0, 1.0)
    cd_f = _skin(re)
    cd_i = cl * cl / (math.pi * 0.75 * _mx(ar, 0.5))
    w, sep = _separated(alpha, re, ar, lev, camber, law, K, logre, CL, CD, LO, TOP, alpha0, step,
                        camber_ref, re0, re1)
    a = abs(alpha)
    sa = math.sin(a)
    cn = K[K_CN_PLATE] + (K[K_CN_LEV] - K[K_CN_PLATE]) * lev
    if law == 1:
        cd_p = w * cn * sa * sa
    elif a < _QUARTER_PI:
        cd_p = w * (sep * math.tan(_mn(a, _QUARTER_PI)))
    else:
        cd_p = w * (cn * sa * sa)
    return cd_f + cd_i + cd_p


@njit(**_JIT)
def _section(alpha, re, ar, lev, alpha_e, K, s_logre, s_n, s_a, s_l, s_d, s_dend,
             has_lift, l_logre, l_n, l_a, l_l, l_peak, drag_past):
    """`fluid.SectionPolar.coefficients` for one strip: ``(cl, cd)``.
    ``drag_past``: 0 normal, 1 extend, 2 hold."""
    sep, plate_by = K[K_SEP], K[K_PLATE_BY]
    lev = _clip(lev, 0.0, 1.0)
    ae = alpha_e
    lg = math.log(_mx(re, 1.0))
    cf = _skin(re)
    nt = s_logre.shape[0]
    if nt == 1:
        n0 = s_n[0]
        cl_t = _interp(ae, s_a[0], s_l[0], n0)
        cd_t = _interp(ae, s_a[0], s_d[0], n0)
        lo, hi, d_end = s_a[0, 0], s_a[0, n0 - 1], s_dend[0]
    else:
        i, t = _bracket(lg, s_logre, nt)
        n0, n1 = s_n[i], s_n[i + 1]
        cl_t = (1.0 - t) * _interp(ae, s_a[i], s_l[i], n0) + t * _interp(ae, s_a[i + 1], s_l[i + 1], n1)
        cd_t = (1.0 - t) * _interp(ae, s_a[i], s_d[i], n0) + t * _interp(ae, s_a[i + 1], s_d[i + 1], n1)
        lo = (1.0 - t) * s_a[i, 0] + t * s_a[i + 1, 0]
        hi = (1.0 - t) * s_a[i, n0 - 1] + t * s_a[i + 1, n1 - 1]
        d_end = (1.0 - t) * s_dend[i] + t * s_dend[i + 1]
    t = _clip(_mx(alpha - hi, lo - alpha) / sep, 0.0, 1.0)
    w = t * t * (3.0 - 2.0 * t)
    if has_lift:
        nl = l_logre.shape[0]
        if nl == 1:
            m0 = l_n[0]
            cl_l = _interp(ae, l_a[0], l_l[0], m0)
            top, peak = l_a[0, m0 - 1], l_peak[0]
        else:
            i, t = _bracket(lg, l_logre, nl)
            m0, m1 = l_n[i], l_n[i + 1]
            cl_l = (1.0 - t) * _interp(ae, l_a[i], l_l[i], m0) + t * _interp(ae, l_a[i + 1], l_l[i + 1], m1)
            top = (1.0 - t) * l_a[i, m0 - 1] + t * l_a[i + 1, m1 - 1]
            peak = (1.0 - t) * l_peak[i] + t * l_peak[i + 1]
        past = _smooth((alpha - hi) / sep)
        cl_t = (1.0 - past) * cl_t + past * cl_l
        cd_n = cf + _mx(cl_l, 0.0) * math.tan(_clip(ae, 0.0, plate_by))
        if drag_past == 0:
            cd_t = (1.0 - past) * cd_t + past * cd_n
        else:
            stall = _mx(peak, hi)
            if drag_past == 1:
                cd_t = cd_t + d_end * (_clip(ae, hi, stall) - hi)
            gone = _smooth((alpha - stall) / sep)
            cd_t = (1.0 - gone) * cd_t + gone * cd_n
        up = _smooth((alpha - top) / _mx(plate_by - top, 1e-6))
        if alpha > hi and top > hi:
            w = up
    w = w + (1.0 - w) * lev
    arm = _mx(ar, 0.5)
    k = 1.0 / (1.0 + 2.0 / arm)
    cn = K[K_CN_PLATE] + (K[K_CN_LEV] - K[K_CN_PLATE]) * lev
    sa, ca = math.sin(alpha), math.cos(alpha)
    cl = (1.0 - w) * k * cl_t + w * cn * sa * ca
    cd = (1.0 - w) * cd_t + w * (cf + cn * sa * sa) + cl * cl / (math.pi * 0.75 * arm)
    return cl, cd


def _section_coefficients(alpha, re, ar, lev, alpha_e, K, pack):
    """`SectionPolar.coefficients` over arrays through `_section` (the test's
    handle on the section kernel)."""
    return _section_many(np.ascontiguousarray(alpha, np.float64), np.ascontiguousarray(re, np.float64),
                         np.ascontiguousarray(ar, np.float64), np.ascontiguousarray(lev, np.float64),
                         np.ascontiguousarray(alpha_e, np.float64), K, *pack)


@njit(**_JIT)
def _section_many(alpha, re, ar, lev, alpha_e, K, s_logre, s_n, s_a, s_l, s_d, s_dend,
                  has_lift, l_logre, l_n, l_a, l_l, l_peak, drag_past):
    n = alpha.shape[0]
    cl, cd = np.empty(n), np.empty(n)
    for i in range(n):
        cl[i], cd[i] = _section(alpha[i], re[i], ar[i], lev[i], alpha_e[i], K, s_logre, s_n, s_a, s_l, s_d,
                                s_dend, has_lift, l_logre, l_n, l_a, l_l, l_peak, drag_past)
    return cl, cd


_DRAG_PAST = {"normal": 0, "extend": 1, "hold": 2}
_NO_SECTION = (np.zeros(1), np.ones(1, np.int64), np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)),
               np.zeros(1), False, np.zeros(1), np.ones(1, np.int64), np.zeros((1, 1)), np.zeros((1, 1)),
               np.zeros(1), 0)


def _padded(rows):
    out = np.zeros((len(rows), max(len(r) for r in rows)))
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


def pack_section(section):
    """A `SectionPolar`'s tables as the padded arrays `_section` reads, kept on
    the section; rebuilt when its tables are replaced."""
    if section is None:
        return _NO_SECTION
    key = (id(section.tables), id(section.lift_tables), id(section._d_end), section.drag_past)
    held = getattr(section, "_jit_pack", None)
    if held is not None and held[0] == key:
        return held[1]
    tabs = section.tables
    pack = [np.array(section._logre, np.float64), np.array([len(t[1]) for t in tabs], np.int64),
            _padded([t[1] for t in tabs]), _padded([t[2] for t in tabs]), _padded([t[3] for t in tabs]),
            np.array(section._d_end, np.float64)]
    lt = section.lift_tables
    if lt is not None:
        pack += [True, np.array(section._lift_logre, np.float64), np.array([len(t[1]) for t in lt], np.int64),
                 _padded([t[1] for t in lt]), _padded([t[2] for t in lt]),
                 np.array([t[1][int(np.argmax(t[2]))] for t in lt], np.float64)]
    else:
        pack += list(_NO_SECTION[6:12])
    pack.append(_DRAG_PAST[section.drag_past])
    pack = tuple(pack)
    section._jit_pack = (key, pack)
    return pack


# --------------------------------------------------------------- the step


@njit(**_JIT)
def _project(pos, body_id, rootid, subtree_com, cdof, anc, b):
    """`ImplicitAeroDamping.projected`: per dof ``k``, ``sum_i b_i |lin_k + rot_k x r_i|^2`` over the strips on the
    bodies it moves (``anc[body, k]``), formed from each body's moments of ``b``."""
    nb, nv = anc.shape
    M = np.zeros((nb, 10))                     # sum b, b x, b y, b z, b xx, b yy, b zz, b xy, b xz, b yz
    for i in range(len(body_id)):
        j = body_id[i]
        c = subtree_com[rootid[j]]
        x, y, z, w = pos[i, 0] - c[0], pos[i, 1] - c[1], pos[i, 2] - c[2], b[i]
        M[j, 0] += w
        M[j, 1] += w * x
        M[j, 2] += w * y
        M[j, 3] += w * z
        M[j, 4] += w * x * x
        M[j, 5] += w * y * y
        M[j, 6] += w * z * z
        M[j, 7] += w * x * y
        M[j, 8] += w * x * z
        M[j, 9] += w * y * z
    out = np.zeros(nv)
    for k in range(nv):
        a0, a1, a2, l0, l1, l2 = cdof[k, 0], cdof[k, 1], cdof[k, 2], cdof[k, 3], cdof[k, 4], cdof[k, 5]
        ll = l0 * l0 + l1 * l1 + l2 * l2
        c0, c1, c2 = l1 * a2 - l2 * a1, l2 * a0 - l0 * a2, l0 * a1 - l1 * a0       # lin x rot
        v = 0.0
        for j in range(nb):
            if anc[j, k] and M[j, 0] != 0.0:
                xx, yy, zz = M[j, 4], M[j, 5], M[j, 6]
                quad = (a0 * a0 * (yy + zz) + a1 * a1 * (xx + zz) + a2 * a2 * (xx + yy)
                        - 2.0 * (a0 * a1 * M[j, 7] + a0 * a2 * M[j, 8] + a1 * a2 * M[j, 9]))
                v += M[j, 0] * ll + 2.0 * (M[j, 1] * c0 + M[j, 2] * c1 + M[j, 3] * c2) + quad
        out[k] = v
    return out


@njit(**_JIT)
def _inflow_update(F, V, rho, dt, w, span, area, two):
    """`fluid.InducedFlow.update`, on ``w`` in place.  ``two`` is 2.0 handed
    in at run time, so that the square the Python code writes as ``** 2`` is
    libm's ``pow`` here as it is there.  The three-term products are BLAS
    ``ddot``'s, which sums them left to right from zero."""
    T = math.sqrt(((0.0 + F[0] * F[0]) + F[1] * F[1]) + F[2] * F[2])
    t0 = t1 = t2 = 0.0
    if not (area <= 1e-9 or T < 1e-9 or rho <= 0.0):
        f0, f1, f2 = F[0] / T, F[1] / T, F[2] / T
        k = T / (2.0 * rho * area)
        v_par = ((0.0 + V[0] * f0) + V[1] * f1) + V[2] * f2
        v_perp2 = (((0.0 + V[0] * V[0]) + V[1] * V[1]) + V[2] * V[2]) - v_par * v_par
        vp2 = 0.0 if 0.0 > v_perp2 else v_perp2
        sk = math.sqrt(k)
        lo = 0.0
        hi = (sk if sk > 1.0 else 1.0) * 4.0 + abs(v_par) + math.sqrt(vp2)
        while hi * math.sqrt(vp2 + math.pow(v_par - hi, two)) - k < 0.0:
            hi *= 2.0
        x = math.sqrt(((0.0 + w[0] * w[0]) + w[1] * w[1]) + w[2] * w[2])
        if lo > x:
            x = lo
        if hi < x:
            x = hi
        if x == 0.0:
            x = 0.5 * hi
        for _ in range(60):
            sq = math.sqrt(vp2 + math.pow(v_par - x, two))
            gx = x * sq - k
            dg = sq + x * (x - v_par) / (1e-12 if 1e-12 > sq else sq)
            if gx < 0.0:
                lo = x
            else:
                hi = x
            if hi - lo < 1e-12 * (1.0 if 1.0 > hi else hi):
                break
            xn = x - gx / dg if dg > 0.0 else 0.5 * (lo + hi)
            x = xn if (lo < xn and xn < hi) else 0.5 * (lo + hi)
        t0, t1, t2 = -f0 * x, -f1 * x, -f2 * x
    a0, a1, a2 = V[0] + t0, V[1] + t1, V[2] + t2
    through = math.sqrt(((0.0 + a0 * a0) + a1 * a1) + a2 * a2)
    tau = 0.5 * span / (0.05 if 0.05 > through else through)
    gain = 1.0 - math.exp(-dt / (1e-6 if 1e-6 > tau else tau))
    w[0] += (t0 - w[0]) * gain
    w[1] += (t1 - w[1]) * gain
    w[2] += (t2 - w[2]) * gain


@njit(**_JIT)
def _apply(xpos, xmat, xipos, cvel, subtree_com, rootid, bodies, pows, body_id, kind, pos_local, span_local, chord_local, normal_local,
           chord, dr, area, volume, volume_buoyant, half_height, aspect_ratio, cd_bluff, ext_local,
           camber, c_rot, dry_mass, dry_inertia, lever2,
           un_x, un_s, un_rev, prev_ma, prev_rho, prev_mbody, prev_pos, half_d, inflow_w, wind, current,
           dt, h, rho_air, rho_water, mu_air, mu_water, added_mass_scale, cd_scale, lift_scale, machine_ar,
           law, cop, ar_mode, entrain,
           has_section, camber_moment, unsteady_live, un_primed, live_inflow, tensor, primed, damp_b,
           has_prev_rho, has_prev_mbody, has_prev_pos, inflow_due, inflow_dt, inflow_span, inflow_area, two,
           K, logre, CL, CD, LO, TOP, alpha0, step, camber_ref, re0, re1,
           s_logre, s_n, s_a, s_l, s_d, s_dend, has_lift, l_logre, l_n, l_a, l_l, l_peak, drag_past):
    """One `fluid.FluidSolver.apply` between its Python calls.  Flags: ``law``
    0 table, 1 legacy, 2 plate; ``cop`` 0 none, 1 plate, 2 insect; ``ar_mode``
    0 inflow, 1 the machine's, 2 each strip's; ``entrain`` 0 off, 1 all growth,
    2 wetting.  Writes ``un_x`` and ``un_s`` in place; everything else it
    returns is a new array, but for ``inflow_w``, which `_inflow_update`
    advances in place at the end when ``inflow_due``.  ``pows`` (n, 3) is the solver's memo of
    ``chord**3`` and ``chord**4`` with the chord they were formed from, kept
    in place and re-formed for a strip whose chord has changed."""
    n = body_id.shape[0]
    nb = xpos.shape[0]
    # Body velocities at the centre of mass, world frame: what
    # ``mj_objectVelocity(mjOBJ_BODY, flg_local=0)`` returns, written out
    # (MuJoCo's ``mju_transformSpatial`` of ``cvel`` from the subtree's centre
    # of mass to the body's).
    vel = np.zeros((nb, 6))
    for k in range(bodies.shape[0]):
        b = bodies[k]
        r = rootid[b]
        g0 = xipos[b, 0] - subtree_com[r, 0]
        g1 = xipos[b, 1] - subtree_com[r, 1]
        g2 = xipos[b, 2] - subtree_com[r, 2]
        vel[b, 0], vel[b, 1], vel[b, 2] = cvel[b, 0], cvel[b, 1], cvel[b, 2]
        vel[b, 3] = cvel[b, 3] - (g1 * cvel[b, 2] - g2 * cvel[b, 1])
        vel[b, 4] = cvel[b, 4] - (g2 * cvel[b, 0] - g0 * cvel[b, 2])
        vel[b, 5] = cvel[b, 5] - (g0 * cvel[b, 1] - g1 * cvel[b, 0])
    sk0, sk1 = _skin(re0), _skin(re1)
    plate_by, sep_c, cn_plate, cn_lev = K[K_PLATE_BY], K[K_SEP], K[K_CN_PLATE], K[K_CN_LEV]
    gravity = K[K_GRAVITY]
    wag_c = 1.0 - K[K_WAG_A1] - K[K_WAG_A2]

    pos = np.empty((n, 3))
    rev = np.empty(n, np.bool_)
    rho_o = np.empty(n)
    vn_o = np.empty(n)
    ms_o = np.empty(n)
    alpha_o = np.empty(n)
    q_o = np.empty(n)
    subf_o = np.empty(n)
    absL = np.empty(n)
    absD = np.empty(n)
    buoy_o = np.empty(n)
    slam_o = np.empty(n)
    strip_b = np.zeros(n)
    wet = np.empty(n, np.bool_)
    ahead = np.empty(n, np.bool_)
    tq = np.empty((n, 3))
    tcm = np.empty((n, 3))
    rho_w = np.empty(n)
    f_wing = np.zeros(3)
    n_wing = 0
    m_body = np.zeros(nb)
    fsum_b = np.zeros(nb)
    wetted = np.zeros(nb)
    fb = np.zeros((nb, 6))

    any_bluff = False
    for i in range(n):
        if kind[i] != 0:
            any_bluff = True
            break

    for i in range(n):
        b = body_id[i]
        wing = kind[i] == 0
        r00, r01, r02 = xmat[b, 0], xmat[b, 1], xmat[b, 2]
        r10, r11, r12 = xmat[b, 3], xmat[b, 4], xmat[b, 5]
        r20, r21, r22 = xmat[b, 6], xmat[b, 7], xmat[b, 8]
        # --- kinematics
        a0, a1, a2 = pos_local[i, 0], pos_local[i, 1], pos_local[i, 2]
        p0 = xpos[b, 0] + _dot(r00, r01, r02, a0, a1, a2)
        p1 = xpos[b, 1] + _dot(r10, r11, r12, a0, a1, a2)
        p2 = xpos[b, 2] + _dot(r20, r21, r22, a0, a1, a2)
        pos[i, 0], pos[i, 1], pos[i, 2] = p0, p1, p2
        a0, a1, a2 = span_local[i, 0], span_local[i, 1], span_local[i, 2]
        s0 = _dot(r00, r01, r02, a0, a1, a2)
        s1 = _dot(r10, r11, r12, a0, a1, a2)
        s2 = _dot(r20, r21, r22, a0, a1, a2)
        a0, a1, a2 = chord_local[i, 0], chord_local[i, 1], chord_local[i, 2]
        c0 = _dot(r00, r01, r02, a0, a1, a2)
        c1 = _dot(r10, r11, r12, a0, a1, a2)
        c2 = _dot(r20, r21, r22, a0, a1, a2)
        a0, a1, a2 = normal_local[i, 0], normal_local[i, 1], normal_local[i, 2]
        n0 = _dot(r00, r01, r02, a0, a1, a2)
        n1 = _dot(r10, r11, r12, a0, a1, a2)
        n2 = _dot(r20, r21, r22, a0, a1, a2)
        o0, o1, o2 = vel[b, 0], vel[b, 1], vel[b, 2]
        arm0, arm1, arm2 = p0 - xipos[b, 0], p1 - xipos[b, 1], p2 - xipos[b, 2]
        ve0 = vel[b, 3] + (o1 * arm2 - o2 * arm1)
        ve1 = vel[b, 4] + (o2 * arm0 - o0 * arm2)
        ve2 = vel[b, 5] + (o0 * arm1 - o1 * arm0)

        # --- medium (flat free surface at z = 0)
        depth = 0.0 - p2
        subf = _clip(0.5 + 0.5 * depth / _mx(half_height[i], 1e-3), 0.0, 1.0)
        rho = rho_air + subf * (rho_water - rho_air)
        if subf == 0.0:                 # pow(x, 1) is x and pow(x, 0) is 1, exactly
            mu = mu_air * 1.0
        elif subf == 1.0:
            mu = 1.0 * mu_water
        else:
            mu = math.pow(mu_air, 1.0 - subf) * math.pow(mu_water, subf)
        ff = _clip(0.5 + 0.5 * depth / 1e-2, 0.0, 1.0)
        u0 = (1.0 - ff) * wind[0] + ff * (current[0] + 0.0)
        u1 = (1.0 - ff) * wind[1] + ff * (current[1] + 0.0)
        u2 = (1.0 - ff) * wind[2] + ff * (current[2] + 0.0)
        if live_inflow:
            if wing:
                u0, u1, u2 = u0 + inflow_w[0], u1 + inflow_w[1], u2 + inflow_w[2]
            else:
                u0, u1, u2 = u0 + 0.0, u1 + 0.0, u2 + 0.0
        vr0, vr1, vr2 = u0 - ve0, u1 - ve1, u2 - ve2

        # --- strip theory
        vs = _dot(vr0, vr1, vr2, s0, s1, s2)
        v0, v1, v2 = vr0 - vs * s0, vr1 - vs * s1, vr2 - vs * s2
        U = _norm(v0, v1, v2)
        U_safe = _mx(U, 1e-6)
        d0, d1, d2 = v0 / U_safe, v1 / U_safe, v2 / U_safe
        q = 0.5 * rho * (U * U)
        mu_safe = _mx(mu, 1e-12)
        re = rho * U * chord[i] / mu_safe
        cos_a = _dot(v0, v1, v2, c0, c1, c2) / U_safe
        sin_a = _dot(v0, v1, v2, n0, n1, n2) / U_safe
        rv = cos_a < 0.0
        alpha = math.atan2(sin_a, (-cos_a if rv else cos_a) + 1e-12)
        if rv:
            alpha = -alpha
        cam = camber[i]
        arc = -cam if rv else cam
        if law == 0:
            shift = 0.0
        elif law == 2:
            shift = 2.0 * arc * (K[K_CAMBER_LIFT0] + (K[K_CAMBER_LIFT1] - K[K_CAMBER_LIFT0])
                                 * _log_ramp(re, K[K_CAMBER_RE0], K[K_CAMBER_RE1]))
        else:
            shift = 2.0 * arc * 1.0
        on_sec = has_section and wing and cam != 0.0 and not rv
        if on_sec:
            shift = 0.0
        alpha = alpha + shift
        omega_s = _dot(o0, o1, o2, s0, s1, s2)

        # --- Wagner lag and the leading-edge vortex
        cc = _mx(chord[i], 1e-6)
        wp0, wp1, wp2 = o0 - omega_s * s0, o1 - omega_s * s1, o2 - omega_s * s2
        ro = U / _mx(_norm(wp0, wp1, wp2) * cc, 1e-9)
        lev = 1.0 - _smooth((ro - K[K_ROSSBY0]) / (K[K_ROSSBY1] - K[K_ROSSBY0]))
        if unsteady_live:
            if un_primed and rv != un_rev[i]:
                un_x[0, i] = 0.0
                un_x[1, i] = 0.0
                un_s[i] = 0.0
            ds = U * dt / cc
            un_s[i] += ds
            un_x[0, i] += (alpha - un_x[0, i]) * (1.0 - math.exp(-K[K_WAG_B1] * 2.0 * ds))
            un_x[1, i] += (alpha - un_x[1, i]) * (1.0 - math.exp(-K[K_WAG_B2] * 2.0 * ds))
            alpha_e = alpha * wag_c + K[K_WAG_A1] * un_x[0, i] + K[K_WAG_A2] * un_x[1, i]
            lev_travel = 1.0 - _smooth((un_s[i] - K[K_TRAVEL0]) / (K[K_TRAVEL1] - K[K_TRAVEL0]))
            lev = _mx(lev, lev_travel)
        else:
            alpha_e = alpha
        if ar_mode == 0:
            ar = K[K_INFLOW_AR]
        elif ar_mode == 1:
            ar = machine_ar
        else:
            ar = aspect_ratio[i]

        la0 = s1 * d2 - s2 * d1
        la1 = s2 * d0 - s0 * d2
        la2 = s0 * d1 - s1 * d0
        lan = _mx(_norm(la0, la1, la2), 1e-12)
        la0, la1, la2 = la0 / lan, la1 / lan, la2 / lan

        # --- circulatory lift and drag
        cl = 0.0
        cd = 0.0
        w_st = 0.0
        if wing:
            if law == 0:
                cl, cd, _w, w_st = _table_one(alpha, re, ar, lev, alpha_e, arc, logre, CL, CD, LO, TOP, alpha0,
                                              step, camber_ref, re0, re1, plate_by, sep_c, cn_plate, cn_lev,
                                              sk0, sk1)
            else:
                if cop != 0 or camber_moment:
                    w_st = _stall_w(alpha, re, arc, ar, law, K, logre, CL, CD, LO, TOP, alpha0, step,
                                    camber_ref, re0, re1)
                cl = _lift(alpha, re, ar, lev, alpha_e, arc, law, K, logre, CL, CD, LO, TOP, alpha0, step,
                           camber_ref, re0, re1)
                cd = _drag(alpha, re, ar, cl, lev, arc, law, K, logre, CL, CD, LO, TOP, alpha0, step,
                           camber_ref, re0, re1)
        if on_sec:
            up = -1.0 if cam < 0.0 else 1.0
            cl_s, cd_s = _section(up * alpha, re, ar, lev, up * alpha_e, K, s_logre, s_n, s_a, s_l, s_d,
                                  s_dend, has_lift, l_logre, l_n, l_a, l_l, l_peak, drag_past)
            cl = up * cl_s
            cd = cd_s
        L = q * area[i] * cl * lift_scale
        D = q * area[i] * cd * cd_scale
        F0 = 0.0 + (L * la0 + D * d0)
        F1 = 0.0 + (L * la1 + D * d1)
        F2 = 0.0 + (L * la2 + D * d2)
        Fc0, Fc1, Fc2 = F0, F1, F2
        if camber_moment:
            if wing:
                cm = (1.0 - w_st) * (1.0 - lev) * math.pi * arc * q * chord[i] * area[i]
            else:
                cm = 0.0
            tcm[i, 0], tcm[i, 1], tcm[i, 2] = cm * s0, cm * s1, cm * s2

        # --- bluff-body drag
        U_full = _norm(vr0, vr1, vr2)
        U_full_safe = _mx(U_full, 1e-6)
        df0, df1, df2 = vr0 / U_full_safe, vr1 / U_full_safe, vr2 / U_full_safe
        if any_bluff:
            if wing:
                F0, F1, F2 = F0 + 0.0, F1 + 0.0, F2 + 0.0
                D = D + 0.0
            else:
                ex, ey, ez = ext_local[i, 0], ext_local[i, 1], ext_local[i, 2]
                v_ax = _dot(vr0, vr1, vr2, s0, s1, s2)
                x0, x1, x2 = vr0 - v_ax * s0, vr1 - v_ax * s1, vr2 - v_ax * s2
                u_cross = _norm(x0, x1, x2)
                ucs = _mx(u_cross, 1e-9)
                dx0, dx1, dx2 = x0 / ucs, x1 / ucs, x2 / ucs
                wetted_a = 2.0 * (ex * ey + ey * ez + ex * ez)
                re_b = rho * abs(v_ax) * ex / mu_safe
                f_axial = cd_scale * (0.5 * rho * abs(v_ax) * v_ax
                                      * (cd_bluff[i] * ey * ez + _skin(re_b) * wetted_a))
                pc = abs(_dot(dx0, dx1, dx2, c0, c1, c2))
                pn = abs(_dot(dx0, dx1, dx2, n0, n1, n2))
                a_side = pc * ex * ez + pn * ex * ey
                f_cross = cd_scale * 0.5 * rho * (u_cross * u_cross) * K[K_CD_CROSS] * a_side
                F0 = F0 + (f_axial * s0 + f_cross * dx0)
                F1 = F1 + (f_axial * s1 + f_cross * dx1)
                F2 = F2 + (f_axial * s2 + f_cross * dx2)
                D = D + (abs(f_axial) + f_cross)

        # --- rotational (Kramer) circulation
        if wing:
            f_rot = -c_rot[i] * rho * U * omega_s * (chord[i] * chord[i]) * dr[i]
        else:
            f_rot = 0.0
        F0, F1, F2 = F0 + f_rot * la0, F1 + f_rot * la1, F2 + f_rot * la2
        if wing:
            if n_wing == 0:
                f_wing[0], f_wing[1], f_wing[2] = F0, F1, F2
            else:
                f_wing[0] += F0
                f_wing[1] += F1
                f_wing[2] += F2
            rho_w[n_wing] = rho
            n_wing += 1

        # --- added mass
        vn = _dot(vr0, vr1, vr2, n0, n1, n2)
        e0, e1, e2 = _mx(ext_local[i, 0], 1e-4), _mx(ext_local[i, 1], 1e-4), _mx(ext_local[i, 2], 1e-4)
        ca0 = _clip(0.5 * (e1 + e2) / (2.0 * e0), 0.05, 10.0)
        ca1 = _clip(0.5 * (e2 + e0) / (2.0 * e1), 0.05, 10.0)
        ca2 = _clip(0.5 * (e0 + e1) / (2.0 * e2), 0.05, 10.0)
        dc0 = _dot(df0, df1, df2, s0, s1, s2)
        dc1 = _dot(df0, df1, df2, c0, c1, c2)
        dc2 = _dot(df0, df1, df2, n0, n1, n2)
        dc0, dc1, dc2 = dc0 * dc0, dc1 * dc1, dc2 * dc2
        moving = (dc0 + dc1) + dc2 > 1e-6
        if wing:
            if tensor:
                t_wing = _mx(ext_local[i, 2], 1e-5)
                col = (rho * dr[i]) * (math.pi * 0.25)
                m0, m1, m2 = col * 0.0, col * (t_wing * t_wing), col * (chord[i] * chord[i])
                if moving:
                    m_el = _dot(dc0, dc1, dc2, m0, m1, m2)
                else:
                    m_el = ((m0 + m1) + m2) / 3.0
            else:
                m_el = rho * math.pi * (chord[i] * chord[i]) * 0.25 * dr[i]
        else:
            if moving:
                ca_eff = _dot(dc0, dc1, dc2, ca0, ca1, ca2)
            else:
                ca_eff = ((ca0 + ca1) + ca2) / 3.0
            m_el = ca_eff * rho * volume[i]
        m_add = m_el * added_mass_scale
        m_body[b] += m_add
        if wing:
            m_s = rho * math.pi * (chord[i] * chord[i]) * 0.25 * dr[i] * added_mass_scale
        else:
            m_s = m_add
        slam_o[i] = abs((m_s - prev_ma[i]) / dt * vn) if primed else 0.0

        # --- buoyancy
        f_buoy = rho_water * gravity * volume_buoyant[i] * subf
        F2 = F2 + f_buoy

        # --- the pitch-rate damping of the centre-of-pressure law
        tr0 = tr1 = tr2 = 0.0
        if cop != 0:
            c_rd = 2.0 * math.pi * ar / (2.0 + math.sqrt(ar * ar + 4.0))
            if wing:
                k_rd = -0.5 * rho * c_rd * omega_s * abs(omega_s) * dr[i]
            else:
                k_rd = 0.0
            if pows[i, 0] != chord[i]:
                pows[i, 1], pows[i, 2] = math.pow(chord[i], 3.0), math.pow(chord[i], 4.0)
                pows[i, 0] = chord[i]
            kf = k_rd * (-26.0 / 192.0) * pows[i, 1]
            mc0, mc1, mc2 = -c0, -c1, -c2
            F0 = F0 + kf * (s1 * mc2 - s2 * mc1)
            F1 = F1 + kf * (s2 * mc0 - s0 * mc2)
            F2 = F2 + kf * (s0 * mc1 - s1 * mc0)
            kt = k_rd * (82.0 / 1024.0) * pows[i, 2]
            tr0, tr1, tr2 = kt * s0, kt * s1, kt * s2

        # --- to the body
        fmag = _norm(F0, F1, F2)
        if damp_b:
            Ud = math.sqrt(2.0 * _mx(q, 0.0) / _mx(rho, 1e-9))
            Us = _mx(Ud, 1e-3)
            if wing:
                slope = 2.0 * math.pi / (1.0 + 2.0 / _mx(ar, 0.1)) * lift_scale
            else:
                slope = 0.0 * lift_scale
            fa = math.sqrt(L * L + D * D)
            strip_b[i] = (2.0 * fa + q * area[i] * slope) / Us if Ud > 1e-3 else 0.0
        fb[b, 0] += F0
        fb[b, 1] += F1
        fb[b, 2] += F2
        fb[b, 3] += arm1 * F2 - arm2 * F1
        fb[b, 4] += arm2 * F0 - arm0 * F2
        fb[b, 5] += arm0 * F1 - arm1 * F0
        if cop != 0:
            if wing:
                a = _mn(abs(alpha), _HALF_PI)
                if cop == 1:
                    sp = 0.5 - 0.75 * math.cos(a) / (4.0 + math.pi * math.sin(a))
                else:
                    sp = _mn(0.06 + 5.01e-3 * (a * _RAD2DEG), 0.5)
                x_cp = (1.0 - w_st) * 0.25 + w_st * sp
                x_geo = 1.0 - x_cp if rv else x_cp
                sh = (x_geo - 0.25) * chord[i]
            else:
                sh = 0.0
            h0, h1, h2 = sh * c0, sh * c1, sh * c2
            tq[i, 0] = (h1 * Fc2 - h2 * Fc1) + tr0
            tq[i, 1] = (h2 * Fc0 - h0 * Fc2) + tr1
            tq[i, 2] = (h0 * Fc1 - h1 * Fc0) + tr2
        fsum_b[b] += fmag
        if entrain == 2 and has_prev_rho:
            wetted[b] += _mx(1.0 - prev_rho[i] / rho, 0.0) * m_add

        # --- what the free surface is about to do (`ImplicitAeroDamping.apply`)
        wet[i] = (0.0 - p2) > -half_d[i]
        if has_prev_pos:
            ahead[i] = (0.0 - (2.0 * p2 - prev_pos[i, 2])) > -half_d[i]
        else:
            ahead[i] = wet[i]

        rev[i] = rv
        rho_o[i] = rho
        vn_o[i] = vn
        ms_o[i] = m_s
        alpha_o[i] = abs(alpha)
        q_o[i] = q
        subf_o[i] = subf
        absL[i] = abs(L)
        absD[i] = abs(D)
        buoy_o[i] = f_buoy

    if cop != 0:
        for i in range(n):
            b = body_id[i]
            fb[b, 3] += tq[i, 0]
            fb[b, 4] += tq[i, 1]
            fb[b, 5] += tq[i, 2]
    if camber_moment:
        for i in range(n):
            b = body_id[i]
            fb[b, 3] += tcm[i, 0]
            fb[b, 4] += tcm[i, 1]
            fb[b, 5] += tcm[i, 2]

    # --- `finish_bodies`
    weight = _pw(dry_mass, 0, nb) * gravity + 1.0
    limit = 60.0 * weight
    total = _pw(fsum_b, 0, nb)
    clamped = total > limit
    if clamped:
        scale = limit / total
        for b in range(nb):
            for k in range(6):
                fb[b, k] *= scale
    for b in range(nb):
        fb[b, 2] += m_body[b] * gravity

    # --- `entrainment_reaction`
    if (entrain == 2 and has_prev_rho) or (entrain == 1 and has_prev_mbody):
        for b in range(nb):
            if entrain == 2:
                dm = _mx(wetted[b] - 0.0, 0.0) / h
            else:
                dm = _mx(m_body[b] - prev_mbody[b], 0.0) / h
            fb[b, 0] -= dm * vel[b, 3]
            fb[b, 1] -= dm * vel[b, 4]
            fb[b, 2] -= dm * vel[b, 5]
            dl = dm * lever2[b]
            fb[b, 3] -= dl * vel[b, 0]
            fb[b, 4] -= dl * vel[b, 1]
            fb[b, 5] -= dl * vel[b, 2]

    mass = np.empty(nb)
    inertia = np.empty((nb, 3))
    for b in range(nb):
        mass[b] = dry_mass[b] + m_body[b]
        ml = m_body[b] * lever2[b]
        inertia[b, 0] = dry_inertia[b, 0] + ml
        inertia[b, 1] = dry_inertia[b, 1] + ml
        inertia[b, 2] = dry_inertia[b, 2] + ml

    dg = np.empty(9)
    dg[0] = _pw(absL, 0, n)
    dg[1] = _pw(absD, 0, n)
    dg[2] = _pw(buoy_o, 0, n)
    dg[3] = _pw(m_body, 0, nb)
    dg[4] = _amax(subf_o, n)
    dg[5] = _pw(subf_o, 0, n) / n
    dg[6] = _amax(alpha_o, n)
    dg[7] = _amax(q_o, n)
    dg[8] = _amax(slam_o, n) if primed else 0.0
    rho_wing = _pw(rho_w, 0, n_wing) / n_wing if n_wing > 0 else 0.0
    if inflow_due:
        # `fluid.machine_flow`: the medium's velocity at the root body's
        # centre of mass less the root body's own
        r = rootid[1]
        g0 = xipos[1, 0] - subtree_com[r, 0]
        g1 = xipos[1, 1] - subtree_com[r, 1]
        g2 = xipos[1, 2] - subtree_com[r, 2]
        ff = _clip(0.5 + 0.5 * (0.0 - xipos[1, 2]) / 1e-2, 0.0, 1.0)
        V = np.empty(3)
        V[0] = ((1.0 - ff) * wind[0] + ff * (current[0] + 0.0)) - (cvel[1, 3] - (g1 * cvel[1, 2] - g2 * cvel[1, 1]))
        V[1] = ((1.0 - ff) * wind[1] + ff * (current[1] + 0.0)) - (cvel[1, 4] - (g2 * cvel[1, 0] - g0 * cvel[1, 2]))
        V[2] = ((1.0 - ff) * wind[2] + ff * (current[2] + 0.0)) - (cvel[1, 5] - (g0 * cvel[1, 1] - g1 * cvel[1, 0]))
        _inflow_update(f_wing, V, rho_wing, inflow_dt, inflow_w, inflow_span, inflow_area, two)
    return (pos, rev, rho_o, vn_o, ms_o, m_body, mass, inertia, fb, strip_b, wet, ahead,
            f_wing, rho_wing, n_wing > 0, dg, clamped)

