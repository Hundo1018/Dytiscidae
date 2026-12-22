"""Quasi-steady blade-element fluid loads for flapping surfaces and bluff bodies.

Why this module exists
----------------------
MuJoCo ships an ellipsoid fluid model, but it does not include buoyancy (a body
of density 500 kg/m^3 still sinks in a fluid of density 1000 kg/m^3 -- verified
directly), and its drag model is not adequate for a flapping wing, where most
of the useful force comes from three effects it does not represent:

  1. a leading-edge vortex that holds lift attached to ~45 degrees of incidence,
  2. rotational (Kramer) circulation during stroke reversal,
  3. added mass -- negligible in air, dominant in water.

So the rigid-body dynamics and contacts come from MuJoCo, and the entire fluid
interaction is computed here and injected through ``xfrc_applied``.

The model
---------
Each lifting surface is discretised into spanwise strips.  For strip *i*:

    v_rel  = u_fluid - v_element                (relative flow, world frame)
    v_2d   = v_rel - (v_rel . s_hat) s_hat      (strip theory: drop spanwise flow)
    alpha  = atan2(v_2d . n_hat, v_2d . c_hat)  (angle of attack)
    q      = 0.5 * rho * |v_2d|^2

    L      = q * dS * CL(alpha, Re, AR, kappa)  along  (s_hat x d_hat)
    D      = q * dS * CD(alpha, Re, AR, CL)  along  d_hat
    F_rot  = C_rot * rho * |v_2d| * omega_s * c^2 * dr   along the lift axis
    F_am   = -d(m_added * v_normal)/dt                   along n_hat
    F_buoy = rho_water * g * V * submerged_fraction      along +Z

Frame convention (verified against a worked example in the tests):
    s_hat  spanwise, root -> tip
    c_hat  chordwise, leading edge -> trailing edge
    n_hat  = s_hat x c_hat   (the "upper" surface normal)
    d_hat  = v_2d / |v_2d|   (downstream direction)
    lift   acts along s_hat x d_hat, positive for positive alpha

The two cross products used to be the other way round -- ``c x s`` and
``d x s`` -- which is self-consistent (both signs flip, so an uncambered wing
lifts correctly) but describes a machine whose wings are upside down: a strip
at +5 deg of geometric incidence reported alpha = -5 deg.  Everything that
reads alpha *without* a matching sign flip was therefore backwards, and one
thing does: the camber shift.  Positive camber subtracted lift.  Stated in the
ordinary aerodynamic convention, as it now is, the sign of alpha is the sign of
incidence and there is nowhere left for that class of bug to hide.

Everything is vectorised over strips with numpy; a 200-strip machine costs
roughly 60 microseconds per step, which keeps a 20 s episode at 500 Hz well
under a second of wall clock.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .medium import GRAVITY, MediumField, SeaState

def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cross product of two (N, 3) arrays.

    ``np.cross`` spends most of its time in ``moveaxis`` and axis normalisation
    rather than in arithmetic; profiling the fluid step showed it accounting for
    roughly a fifth of the entire simulation cost.  Writing the three components
    out directly removes that overhead.
    """
    return np.stack(
        (
            a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
            a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
            a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0],
        ),
        axis=1,
    )


#: Cross-flow drag coefficient of a blunt body, referenced to the side area it
#: presents to the cross component of the stream.  1.1 is the circular-cylinder
#: value across the Reynolds range this machine operates in.  It is deliberately
#: a different number from ``cd_bluff``, which is the axial coefficient: using
#: one value for both collapses the resultant back onto the flow direction and
#: with it the body's lift.
CD_CROSSFLOW = 1.1

# Kinds of element.
WING = 0  # a lifting strip: generates lift, induced drag, rotational lift
BLUFF = 1  # a volume: pressure drag, buoyancy, added mass, no circulation


@dataclass(eq=False)
class PanelSet:
    """The fluid-facing discretisation of a machine.

    All geometry is stored in the *local frame of the owning body*, so it is
    built once at compile time and transformed each step.

    Attributes
    ----------
    body_id : (N,) int
        MuJoCo body index each element is rigidly attached to.
    pos_local : (N, 3)
        Element centroid in the owning body's frame.
    span_local, chord_local : (N, 3)
        Orthonormal span and chord axes in the owning body's frame.  The normal
        is derived as ``chord x span``.
    chord : (N,)
        Chord length, m.  For bluff elements, the streamwise extent.
    dr : (N,)
        Spanwise width of the strip, m.
    volume : (N,)
        Outer envelope volume, m^3.  Drives added mass of bluff bodies -- a
        flooded fairing is exactly as hard to accelerate as a sealed one.
    volume_buoyant : (N,)
        Volume that generates net buoyancy, m^3.  Defaults to ``volume`` when
        not given, which is right for a wing strip and wrong for a flooded
        fairing, so the phenotype always sets it explicitly.
    half_height : (N,)
        Half of the vertical extent, m.  Sets the width of the free-surface
        blend for this element.
    kind : (N,) int
        WING or BLUFF.
    aspect_ratio : (N,)
        Aspect ratio of the *surface this strip belongs to* (not of the strip).
        Used for the induced-drag and lift-slope corrections.
    cd_bluff : (N,)
        Pressure drag coefficient for BLUFF elements, referenced to the
        *projected* area, not to ``area``.
    ext_local : (N, 3)
        Extent of a BLUFF element along its own span, chord and normal axes, m.
        This is what makes a bluff element's drag depend on which way round it
        is: the projected area is recomputed each step from the flow direction
        and these three numbers.  Defaults to the strip's own dimensions, which
        is right for a wing and for a capsule stand-in alike.
    """

    body_id: np.ndarray
    pos_local: np.ndarray
    span_local: np.ndarray
    chord_local: np.ndarray
    chord: np.ndarray
    dr: np.ndarray
    volume: np.ndarray
    half_height: np.ndarray
    kind: np.ndarray
    aspect_ratio: np.ndarray
    cd_bluff: np.ndarray
    #: Fraction of chord at which the strip pitches. 0.25 is the quarter-chord.
    pitch_axis: np.ndarray = field(default=None)  # type: ignore[assignment]
    volume_buoyant: np.ndarray = field(default=None)  # type: ignore[assignment]
    ext_local: np.ndarray = field(default=None)  # type: ignore[assignment]
    #: Section camber as a fraction of chord.  Sets the zero-lift angle: a
    #: cambered section lifts at zero incidence and stops lifting at a negative
    #: one.  This was generated by the CPPN, stored on the surface, described in
    #: the docstring as driving the zero-lift angle -- and never read by
    #: anything.  Camber is the single most important property a section has,
    #: and for the whole project it was a gene that did nothing.
    camber: np.ndarray = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        n = len(self.body_id)
        if self.pitch_axis is None:
            self.pitch_axis = np.full(n, 0.25)
        if self.volume_buoyant is None:
            self.volume_buoyant = np.array(self.volume, dtype=float)
        if self.camber is None:
            self.camber = np.zeros(n)
        if self.ext_local is None:
            self.ext_local = np.stack(
                [self.dr, self.chord, 2.0 * self.half_height], axis=1
            ) if n else np.zeros((0, 3))
        self.area = self.chord * self.dr
        # Normal axis, n = s x c: for a wing with span +Y and chord aft along
        # -X, that is +Z.  Upper surface up.
        self.normal_local = np.cross(self.span_local, self.chord_local)
        norms = np.linalg.norm(self.normal_local, axis=1, keepdims=True)
        self.normal_local = self.normal_local / np.maximum(norms, 1e-12)
        self.n = n

    @property
    def total_area(self) -> float:
        return float(self.area[self.kind == WING].sum())

    @property
    def total_volume(self) -> float:
        return float(self.volume.sum())

    @staticmethod
    def empty() -> "PanelSet":
        z3 = np.zeros((0, 3))
        z1 = np.zeros(0)
        return PanelSet(
            body_id=np.zeros(0, dtype=int),
            pos_local=z3,
            span_local=z3,
            chord_local=z3,
            chord=z1,
            dr=z1,
            volume=z1,
            half_height=z1,
            kind=np.zeros(0, dtype=int),
            aspect_ratio=z1,
            cd_bluff=z1,
            pitch_axis=z1,
            volume_buoyant=z1,
            ext_local=z3,
            camber=z1,
        )

    @staticmethod
    def concat(sets: list["PanelSet"]) -> "PanelSet":
        sets = [s for s in sets if s.n > 0]
        if not sets:
            return PanelSet.empty()
        cat = lambda name: np.concatenate([getattr(s, name) for s in sets])  # noqa: E731
        return PanelSet(
            body_id=cat("body_id"),
            pos_local=cat("pos_local"),
            span_local=cat("span_local"),
            chord_local=cat("chord_local"),
            chord=cat("chord"),
            dr=cat("dr"),
            volume=cat("volume"),
            half_height=cat("half_height"),
            kind=cat("kind"),
            aspect_ratio=cat("aspect_ratio"),
            cd_bluff=cat("cd_bluff"),
            pitch_axis=cat("pitch_axis"),
            volume_buoyant=cat("volume_buoyant"),
            ext_local=np.concatenate([s.ext_local for s in sets], axis=0),
            camber=cat("camber"),
        )


# --------------------------------------------------------------------------
# Coefficient models
# --------------------------------------------------------------------------


def skin_friction_cd(re: np.ndarray) -> np.ndarray:
    """Two-sided skin friction coefficient of a flat plate.

    Blends the laminar Blasius result into the turbulent 1/7-power result
    around Re = 5e5.  Clamped at low Re so that a strip that is momentarily at
    rest (every flapping stroke has two of these per cycle) does not produce an
    infinite coefficient.
    """
    re = np.maximum(re, 1.0)
    lam = 1.328 / np.sqrt(re)
    turb = 0.074 / re**0.2
    w = 1.0 / (1.0 + np.exp(-(np.log10(re) - 5.7) * 4.0))
    return 2.0 * ((1.0 - w) * lam + w * turb)


#: How far past the stall angle the attached flow takes to separate completely:
#: the handover starts *at* the stall angle and is finished this far beyond it.
#:
#: 2026-09-23 (MATH_AUDIT F-08): the handover used to run from zero incidence to
#: ``alpha_stall + 16 deg``, so CL rose monotonically all the way to 45 deg and
#: the model had no stall at all.  Thin plates at Re 1e4-1e5 lose attached flow
#: within a few degrees of stall; 6 degrees is a modelling choice, recorded as
#: such in `docs/MATH_AUDIT.md`, not a measurement.
SEPARATION_COMPLETE = np.radians(6.0)

#: The same width under `law="plate"` (repair R1, 2026-11-17): 4 degrees, over
#: which 4-6% cambered plates drop from their maximum to their plateau
#: (McArthur 2008 figs 5.1-5.2).
PLATE_SEPARATION = np.radians(4.0)

#: Reynolds numbers between which a thin arc's camber lift grows from
#: `CAMBER_LIFT[0]` to `CAMBER_LIFT[1]` of thin-airfoil theory's (linear in
#: log Re): a 5% arc carries CL 0.2 at zero incidence at Re 1e4-2e4, not
#: 4 pi f = 0.63, and theory's value only near Re 4e5.  A fit to three
#: plates in three tunnels, +-0.1 (experiments/flapper/sections/
#: TYPED_CONSTANTS_SOURCES.md, A.2).
CAMBER_RE = (2.0e4, 3.0e5)
CAMBER_LIFT = (0.3, 0.9)

#: A thin plate's maximum lift, ``min(PLATE_CLMAX[0] + PLATE_CLMAX[1] f, cap)``:
#: 0.70 flat, 1.02 at 4% camber, and a cap of `PLATE_CAP[0]` up to Re
#: `PLATE_CAP_RE[0]` rising to `PLATE_CAP[1]` at `PLATE_CAP_RE[1]`.  Past it the
#: lift settles `PLATE_DROP[0] + PLATE_DROP[1] f` lower (at most
#: `PLATE_DROP[2]`) and holds until the separated plate's lift exceeds it.
#: Same source and status as `CAMBER_RE`: a fit to the table there, scatter
#: +-0.07, for sections up to about 4% thick; a round-nosed section of 6% and
#: more is another regime and wants a `SectionPolar`.
PLATE_CLMAX = (0.70, 8.0)
PLATE_CAP = (1.10, 1.30)
PLATE_CAP_RE = (2.0e5, 1.0e6)
PLATE_DROP = (0.04, 3.5, 0.25)

#: Normal-force coefficient of the separated branch, ``CL = CN sin a cos a``,
#: ``CD = CN sin^2 a``.  1.98 is a flat plate broadside (the pressure-drag
#: constant this module always used); 3.4 is a wing carrying a stable
#: leading-edge vortex -- Dickinson, Lehmann & Sane 1999's robofly fit gives
#: CD(90) = 3.46 and CL(45) = 1.80, i.e. CN ~ 3.4-3.6.  One CN for both
#: coefficients, because a separated plate is loaded normal to itself.
CN_PLATE = 1.98
CN_LEV = 3.4

#: The lift and drag law of a lifting strip that has no `SectionPolar`:
#: `FluidSolver.stall_law`'s default, and what the Mojo kernel and the device
#: path are launched with.  "legacy", "plate" (numpy only) or "table".
DEFAULT_STALL_LAW = "table"


def _log_ramp(re, lo, hi):
    """0 at ``re <= lo``, 1 at ``re >= hi``, linear in log10 between."""
    return np.clip((np.log10(np.maximum(re, 1.0)) - np.log10(lo)) / (np.log10(hi) - np.log10(lo)),
                   0.0, 1.0)


def camber_lift_factor(re):
    """The share of thin-airfoil theory's camber lift a thin arc makes at
    this Reynolds number (`CAMBER_RE`)."""
    return CAMBER_LIFT[0] + (CAMBER_LIFT[1] - CAMBER_LIFT[0]) * _log_ramp(re, *CAMBER_RE)


def plate_lift_limit(alpha, re, camber=0.0):
    """``(CLmax, plateau)`` of a thin plate of signed camber ``camber`` (as
    the flow meets it: positive when it lifts towards positive ``alpha``).
    On the other side, where it would lift away from its convex face, the
    flat plate's values are used: there is no data for that side."""
    f = np.where(np.asarray(alpha) * camber >= 0.0, np.abs(camber), 0.0)
    cap = PLATE_CAP[0] + (PLATE_CAP[1] - PLATE_CAP[0]) * _log_ramp(re, *PLATE_CAP_RE)
    clmax = np.minimum(PLATE_CLMAX[0] + PLATE_CLMAX[1] * f, np.maximum(cap, PLATE_CLMAX[0]))
    return clmax, clmax - np.minimum(PLATE_DROP[0] + PLATE_DROP[1] * f, PLATE_DROP[2])


def _stall(alpha, re, camber=0.0, ar=None, law="legacy"):
    """Static stall angle and the attached-to-separated weight ``w``.

    ``w`` is 0 up to the stall angle and reaches 1 ``SEPARATION_COMPLETE``
    beyond it, a smoothstep, so ``w`` and ``w'`` are exactly zero at zero
    incidence (F-05) and the attached lift peaks at stall and falls after it
    (F-08).

    law "plate" (2026-11-17, repair R1): the strip stalls where its attached
    lift reaches a thin plate's measured maximum, `plate_lift_limit`, so the
    angle is ``CLmax / slope`` with the slope the attached branch uses
    (``ar``: the Helmholtz aspect ratio, None for two-dimensional).  ``alpha``
    is the lift angle, camber shift included.

    law "table": `table_coefficients`.

    law "legacy" (every score stored before 2026-11-17):
    11 deg times a Reynolds factor over 6 deg, neither with a source, 3-5 deg
    late and 0.3-0.5 high for a flat wing (RESULT_W5 P4).  The rotor model
    was fitted with it and names it.
    """
    if law == "table":
        # the tables hold their own stall; ``w`` is the share of the separated
        # plate past their measured angles
        return None, table_coefficients(alpha, re, 1e12, 0.0, None, camber)[2]
    if law == "legacy":
        alpha_stall = np.radians(11.0) * np.clip(
            0.55 + 0.45 * np.log10(np.maximum(re, 10.0)) / 5.0, 0.5, 1.0)
        t = np.clip((np.abs(alpha) - alpha_stall) / SEPARATION_COMPLETE, 0.0, 1.0)
        return alpha_stall, t * t * (3.0 - 2.0 * t)
    slope = 2.0 * np.pi if ar is None else 2.0 * np.pi / (1.0 + 2.0 / np.maximum(ar, 0.5))
    clmax, _ = plate_lift_limit(alpha, re, camber)
    alpha_stall = clmax / slope
    t = np.clip((np.abs(alpha) - alpha_stall) / PLATE_SEPARATION, 0.0, 1.0)
    return alpha_stall, t * t * (3.0 - 2.0 * t)


def _separated(alpha, re, ar, lev, camber, law):
    """``(w, |cl_sep|)``: the handover weight with the vortex's pull in it,
    and the size of the separated branch's lift.  Past stall a thin plate
    holds a plateau until the flat plate's ``CN sin a cos a`` exceeds it
    (repair R1); the vortex weights the plateau out as it does the attached
    branch."""
    cn = CN_PLATE + (CN_LEV - CN_PLATE) * lev
    a = np.abs(alpha)
    plate = cn * np.sin(a) * np.cos(a)
    _, t = _stall(alpha, re, camber, ar, law)
    if law != "legacy":
        _, plateau = plate_lift_limit(alpha, re, camber)
        plate = np.where(a < 0.25 * np.pi, np.maximum(plate, (1.0 - lev) * t * plateau), plate)
    return t + (1.0 - t) * lev, plate


def chordwise_cop(alpha: np.ndarray, re: np.ndarray, law: str, camber=0.0, ar=None,
                  stall_law: str = "legacy") -> np.ndarray:
    """Centre of pressure of a strip's lift and drag, as a fraction of chord
    from the edge the flow meets.

    Attached flow keeps it at the quarter chord, where thin-airfoil theory and
    the solver's strip placement put it; it moves to the separated law by the
    stall weight ``w`` that `lift_coefficient` uses.  Separated laws:

    * "plate": the Kirchhoff-Rayleigh free-streamline plate,
      1/2 - 3 cos(a) / (4 (4 + pi sin(a))): 0.415 at 45 deg, 0.5 at 90.  The
      sweeping plate of Percin & van Oudheusden (2015, Re 1e4, water) put it
      near 0.41 at 45 deg (torque over force, read from Wang et al. 2016
      fig. 11).
    * "insect": the fit to a dynamically scaled hawkmoth wing (Han et al.
      2015, in Wang et al. 2016 fig. 6), 0.06 + 0.00501 a[deg]: 0.29 at 45.
    """
    a = np.minimum(np.abs(alpha), np.pi / 2)
    _, w = _stall(alpha, re, camber, ar, stall_law)
    if law == "plate":
        sep = 0.5 - 0.75 * np.cos(a) / (4.0 + np.pi * np.sin(a))
    elif law == "insect":
        sep = np.minimum(0.06 + 5.01e-3 * np.degrees(a), 0.5)
    else:
        raise ValueError(f"unknown centre-of-pressure law {law!r}")
    return (1.0 - w) * 0.25 + w * sep


def lift_coefficient(
    alpha: np.ndarray, re: np.ndarray, ar: np.ndarray,
    lev: np.ndarray, alpha_e: np.ndarray | None = None,
    camber: np.ndarray | float = 0.0, law: str = "legacy",
) -> np.ndarray:
    """Lift coefficient: attached below stall, separated normal force above.

    Attached: the Helmholtz slope ``2 pi / (1 + 2/AR)`` on the *effective*
    incidence ``alpha_e`` -- the Wagner-lagged angle the circulation has had
    time to build to (``alpha`` itself when none is given).  With the solver's
    inflow on, ``AR`` is passed as effectively infinite, because the downwash
    that the Helmholtz factor stands in for is then in the flow itself.

    Separated: ``CN sin(alpha) cos(alpha)`` with ``CN`` raised from a flat
    plate's 1.98 to 3.4 by the leading-edge vortex strength ``lev`` in [0, 1].
    ``lev`` used to be the reduced *pitch rate* (F-02), which is zero on a wing
    that revolves at fixed incidence -- the robofly -- and read CL 1.10 where
    the robofly measures 1.80.  The solver now forms ``lev`` from the strip's
    Rossby number and its travel since the flow last reversed.
    """
    lev = np.clip(lev, 0.0, 1.0)
    ae = alpha if alpha_e is None else alpha_e
    cl_alpha = 2.0 * np.pi / (1.0 + 2.0 / np.maximum(ar, 0.5))
    cl_att = cl_alpha * ae
    # A strong LEV is separated flow from the leading edge on: the robofly's
    # CL is CN sin a cos a from a few degrees up (0.55 at 9 deg; CN 3.5 gives
    # 0.54).  So the LEV strength also moves the handover toward the separated
    # branch, all the way at lev = 1 (inside `_separated`).
    w, sep = _separated(alpha, re, ar, lev, camber, law)
    if law == "legacy":
        # the stored scores' own expression, to the bit
        return (1.0 - w) * cl_att + w * (CN_PLATE + (CN_LEV - CN_PLATE) * lev) * np.sin(alpha) * np.cos(alpha)
    return (1.0 - w) * cl_att + w * np.sign(alpha) * sep


def drag_coefficient(
    alpha: np.ndarray, re: np.ndarray, ar: np.ndarray, cl: np.ndarray,
    lev: np.ndarray | float = 0.0, camber: np.ndarray | float = 0.0, law: str = "legacy",
) -> np.ndarray:
    """Skin friction, plus induced drag, plus separated pressure drag.

    The pressure term ``CN sin^2 a`` belongs to separated flow only.  It was
    applied at every incidence, so attached flow paid a flat plate's pressure
    drag and had no leading-edge suction; a cambered section lost L/D for being
    cambered (12.2 against 15.2 flat at AR 6.6, F-12).  Weighted by the same
    handover as the lift now.  Induced drag ``CL^2 / (pi e AR)`` vanishes when
    the solver passes an effectively infinite AR because its inflow model is
    producing the downwash itself.
    """
    lev = np.clip(lev, 0.0, 1.0)
    cd_f = skin_friction_cd(re)
    # Oswald efficiency: low for the stubby, highly twisted surfaces this
    # pipeline tends to generate.
    oswald = 0.75
    cd_i = cl * cl / (np.pi * oswald * np.maximum(ar, 0.5))
    # Separated flow loads the strip normal to its chord, so its pressure
    # drag is its lift times tan(alpha): ``CN sin^2 a`` on the plate branch,
    # and the plateau's own share where a thin plate holds one (repair R1).
    w, sep = _separated(alpha, re, ar, lev, camber, law)
    a = np.abs(alpha)
    sa = np.sin(a)
    cn = CN_PLATE + (CN_LEV - CN_PLATE) * lev
    # the plateau lives below 45 deg; from there on it is the plate itself,
    # written directly so that broadside (tan -> infinity) is exact
    if law == "legacy":
        cd_p = w * cn * sa * sa            # the stored scores' own expression, to the bit
    else:
        cd_p = w * np.where(a < 0.25 * np.pi, sep * np.tan(np.minimum(a, 0.25 * np.pi)), cn * sa * sa)
    return cd_f + cd_i + cd_p


class SectionPolar:
    """A wing section's measured lift and drag, for `FluidSolver.section`.

    ``tables``: one ``(reynolds, alpha_rad, cl, cd)`` per Reynolds number, the
    angles ascending, covering the range the section was measured over (for
    the UIUC low-speed tests: about -5 deg to stall).  Inside that range the
    coefficients are the table's, linear in the angle and in log Reynolds
    number between tables, held at the nearest table outside them.  Past
    either end the strip goes over to the solver's separated plate
    (``CN sin a cos a``, ``CN sin^2 a``) across `SEPARATION_COMPLETE`, as the
    default law does past its stall angle, and a leading-edge vortex takes it
    there at any angle (``lev``), also as the default does.

    What the default law has instead: a lift slope of 2 pi at every angle up
    to 11 deg, a camber that only shifts the zero-lift angle, and a laminar
    flat plate's skin friction for the whole profile drag (0.008 at Re 1e5;
    measured sections there have 0.009-0.023 at their best and several times
    that off it).  The table is two-dimensional data: with the solver's
    inflow on it is used as it is, and otherwise the lift is scaled by the
    Helmholtz factor and the induced drag added, as for the default.

    ``lift_tables`` (optional): one ``(reynolds, alpha_rad, cl)`` per Reynolds
    number, the section's lift measured on past the end of the drag table
    (UIUC ran lift to 18-24 deg on a balance, drag only to about 11 deg with a
    wake rake).  Past the drag table the lift is then this measurement up to
    its last angle, and the drag, which nobody measured there, is the force
    normal to the chord that the measured lift implies, ``cl tan a`` and skin
    friction, entered across `SEPARATION_COMPLETE`.  The plate takes over from
    the last measured angle to `PLATE_BY`.  Without it the plate took over
    within 6 deg of the drag table's end and read 0.12-0.41 below these same
    lift runs there (experiments/flapper, RESULT_W3_section.md, RESULT_W5).

    ``drag_past`` (with ``lift_tables``): what the drag is between the drag
    table's end and the angle the lift run peaks at, a band of 1-2 deg that
    nobody measured and in which the lift is still rising.  "normal" (the
    default, pass W5): ``cl tan a`` from the drag table's end, which stalls
    the drag before the lift.  "extend": the drag table continued in a
    straight line at its own end slope (least squares, last three points) up
    to the lift's peak, and ``cl tan a`` from there.  "hold": its last value
    held up to the peak.  Pass W8 (experiments/flapper, RESULT_W8).
    """

    #: The angle by which a stalled section is on the plate law.  At 30 deg the
    #: plate is within 0.06 of a 2D NACA 0012 and within 0.08 of a NACA 4409
    #: wing of aspect ratio 6, in lift and in drag; at 25 deg it is 0.23 under
    #: the wing (experiments/flapper/RESULT_W5_separated.md).
    PLATE_BY = np.radians(30.0)

    def __init__(self, name: str, tables, lift_tables=None, drag_past: str = "normal") -> None:
        self.name = name
        if drag_past not in ("normal", "extend", "hold"):
            raise ValueError(f"unknown drag_past {drag_past!r}")
        self.drag_past = drag_past
        self.lift_tables = None
        if lift_tables:
            self.lift_tables = sorted(((float(r), np.asarray(a, float), np.asarray(l, float))
                                       for r, a, l in lift_tables), key=lambda t: t[0])
            for _, a, l in self.lift_tables:
                if len(a) < 3 or np.any(np.diff(a) <= 0) or len(l) != len(a):
                    raise ValueError(f"section {name!r}: a lift table needs three or more ascending angles")
            self._lift_logre = np.log([t[0] for t in self.lift_tables])
        self.tables = sorted(((float(r), np.asarray(a, float), np.asarray(l, float), np.asarray(d, float))
                              for r, a, l, d in tables), key=lambda t: t[0])
        if not self.tables:
            raise ValueError("a section needs at least one table")
        for _, a, l, d in self.tables:
            if len(a) < 3 or np.any(np.diff(a) <= 0) or len(l) != len(a) or len(d) != len(a):
                raise ValueError(f"section {name!r}: a table needs three or more ascending angles")
        self._logre = np.log([t[0] for t in self.tables])
        # the drag table's own trend past its last angle (constant per table)
        self._d_end = [max(float(np.polyfit(a[-3:], d[-3:], 1)[0]), 0.0) for _, a, _, d in self.tables]

    def _at(self, alpha, re):
        """Table values and the measured range's two ends at each strip's Re."""
        vals = np.array([[np.interp(alpha, a, l), np.interp(alpha, a, d),
                          np.full_like(alpha, a[0]), np.full_like(alpha, a[-1]),
                          np.full_like(alpha, e)]
                         for (_, a, l, d), e in zip(self.tables, self._d_end)])   # (n_re, 5, n)
        if len(self.tables) == 1:
            return vals[0]
        x = np.clip(np.log(np.maximum(re, 1.0)), self._logre[0], self._logre[-1])
        i = np.clip(np.searchsorted(self._logre, x) - 1, 0, len(self.tables) - 2)
        t = (x - self._logre[i]) / (self._logre[i + 1] - self._logre[i])
        n = np.arange(alpha.shape[0])
        return (1.0 - t) * vals[i, :, n].T + t * vals[i + 1, :, n].T

    def _lift_at(self, alpha, re):
        """The lift run's value, its last measured angle and the angle of its
        peak at each strip's Re."""
        vals = np.array([[np.interp(alpha, a, l), np.full_like(alpha, a[-1]),
                          np.full_like(alpha, a[int(np.argmax(l))])]
                         for _, a, l in self.lift_tables])                 # (n_re, 3, n)
        if len(self.lift_tables) == 1:
            return vals[0]
        x = np.clip(np.log(np.maximum(re, 1.0)), self._lift_logre[0], self._lift_logre[-1])
        i = np.clip(np.searchsorted(self._lift_logre, x) - 1, 0, len(self.lift_tables) - 2)
        t = (x - self._lift_logre[i]) / (self._lift_logre[i + 1] - self._lift_logre[i])
        n = np.arange(alpha.shape[0])
        return (1.0 - t) * vals[i, :, n].T + t * vals[i + 1, :, n].T

    def table_part(self, alpha, re, alpha_e=None):
        """``(cl, cd, w)``: the measured part of `coefficients`, two-
        dimensional, and the share ``w`` of the separated plate that replaces
        it outside the measured angles (before any leading-edge vortex)."""
        alpha, re = np.asarray(alpha, float), np.asarray(re, float)
        ae = alpha if alpha_e is None else alpha_e
        cl_t, cd_t, lo, hi, d_end = self._at(ae, re)
        t = np.clip(np.maximum(alpha - hi, lo - alpha) / SEPARATION_COMPLETE, 0.0, 1.0)
        w = t * t * (3.0 - 2.0 * t)
        if self.lift_tables is not None:
            cl_l, top, peak = self._lift_at(ae, re)
            # past the drag table: the measured lift, and the drag it implies
            # on a section loaded normal to its chord
            past = _smoothstep((alpha - hi) / SEPARATION_COMPLETE)
            cl_t = (1.0 - past) * cl_t + past * cl_l
            cd_n = skin_friction_cd(re) + np.maximum(cl_l, 0.0) * np.tan(np.clip(ae, 0.0, self.PLATE_BY))
            if self.drag_past == "normal":
                cd_t = (1.0 - past) * cd_t + past * cd_n
            else:
                # the lift is still rising up to its peak: the drag follows
                # the table's own trend that far, and stalls with the lift
                stall = np.maximum(peak, hi)
                if self.drag_past == "extend":
                    cd_t = cd_t + d_end * (np.clip(ae, hi, stall) - hi)
                gone = _smoothstep((alpha - stall) / SEPARATION_COMPLETE)
                cd_t = (1.0 - gone) * cd_t + gone * cd_n
            up = _smoothstep((alpha - top) / np.maximum(self.PLATE_BY - top, 1e-6))
            w = np.where((alpha > hi) & (top > hi), up, w)
        return cl_t, cd_t, w

    def coefficients(self, alpha, re, ar, lev, alpha_e=None):
        """``(cl, cd)`` for incidence ``alpha`` measured towards the section's
        upper side.  ``alpha_e`` is the Wagner-lagged incidence the attached
        lift is read at."""
        alpha, re = np.asarray(alpha, float), np.asarray(re, float)
        lev = np.clip(lev, 0.0, 1.0)
        cl_t, cd_t, w = self.table_part(alpha, re, alpha_e)
        w = w + (1.0 - w) * lev
        k = 1.0 / (1.0 + 2.0 / np.maximum(ar, 0.5))
        cn = CN_PLATE + (CN_LEV - CN_PLATE) * lev
        sa, ca = np.sin(alpha), np.cos(alpha)
        cl = (1.0 - w) * k * cl_t + w * cn * sa * ca
        cd = (1.0 - w) * cd_t + w * (skin_friction_cd(re) + cn * sa * sa) \
            + cl * cl / (np.pi * 0.75 * np.maximum(ar, 0.5))
        return cl, cd


#: `fluid_jit` when the compiled step is on, else None (`use_compiled`).
_COMPILED = None


def use_compiled(on: bool = True) -> bool:
    """Run `FluidSolver.apply`'s per-strip arithmetic, and `table_coefficients`,
    through `fluid_jit` (numba) instead of numpy: the same arithmetic in the
    same order, 1.56 ms -> 0.10 ms a call for the 161-strip flapper
    (2026-11-28; `tests/test_fluid_jit.py` holds the two paths together).  On at
    import since 2026-12-19 where numba is installed; ``DYTISCIDAE_FLUID_JIT=0``
    keeps the numpy path.  It can be switched
    between two steps.  Returns whether it is on: False when numba is not
    installed."""
    global _COMPILED
    if not on:
        _COMPILED = None
        return False
    try:
        from . import fluid_jit
    except ImportError:
        _COMPILED = None
        return False
    _COMPILED = fluid_jit
    return True


#: `fluid_jit._apply`'s codes for `FluidSolver.stall_law` and `.cop_law`.
_JIT_LAW = {"table": 0, "legacy": 1, "plate": 2}
_JIT_COP = {None: 0, "plate": 1, "insect": 2}
_JIT_CONST: tuple = ((), None)


def _jit_constants() -> np.ndarray:
    """This module's constants as the vector `fluid_jit`'s kernels index
    (``fluid_jit.K_*``), read at each call so the compiled step follows a
    constant that is changed here."""
    global _JIT_CONST
    key = (float(SectionPolar.PLATE_BY), float(SEPARATION_COMPLETE), CN_PLATE, CN_LEV, float(PLATE_SEPARATION),
           *CAMBER_RE, *CAMBER_LIFT, *PLATE_CLMAX, *PLATE_CAP, *PLATE_CAP_RE, *PLATE_DROP, *WAGNER_A,
           *WAGNER_B, *LEV_TRAVEL, *LEV_ROSSBY, INFLOW_AR, CD_CROSSFLOW, GRAVITY)
    if key != _JIT_CONST[0]:
        _JIT_CONST = (key, np.array(key, dtype=np.float64))
    return _JIT_CONST[1]


def _thin_plate(section, alpha, alpha_e, re):
    """One anchor of `table_coefficients`: its baked row values at the lagged
    angle and the weight ``w`` by which the strip has left the measured range
    for the separated plate.  Angles towards the convex side."""
    from . import thin_plate_tables as T
    x = np.clip(np.log(np.maximum(re, 1.0)), np.log(T.RE_NODES[0]), np.log(T.RE_NODES[-1]))
    logre = np.log(T.RE_NODES)
    j = np.clip(np.searchsorted(logre, x) - 1, 0, len(logre) - 2)
    t = (x - logre[j]) / (logre[j + 1] - logre[j])
    u = np.clip((alpha_e - T.ALPHA0) / T.STEP, 0.0, T.CL.shape[2] - 1.0)
    k = np.minimum(u.astype(int), T.CL.shape[2] - 2)
    f = u - k

    def read(tab):
        row = lambda jj: (1.0 - f) * tab[section, jj, k] + f * tab[section, jj, k + 1]
        return (1.0 - t) * row(j) + t * row(j + 1)

    lo = (1.0 - t) * T.LO[section, j] + t * T.LO[section, j + 1]
    top = (1.0 - t) * T.TOP[section, j] + t * T.TOP[section, j + 1]
    w = np.maximum(_smoothstep((alpha - top) / (SectionPolar.PLATE_BY - top)),
                   _smoothstep((lo - alpha) / SEPARATION_COMPLETE))
    return read(T.CL), read(T.CD), w


def table_coefficients(alpha, re, ar, lev, alpha_e=None, camber=0.0):
    """``(cl, cd, w)`` of a thin plate of signed camber ``camber`` from two
    measured sections: the UIUC flat plate and Goe 417a (5.78% camber), linear
    in the camber between them at the same angle towards the convex side, the
    arc's values held past it.  The default law since 2026-11-17 (repair R3,
    experiments/physics_extremes/PREREG_R3_table.md); the tables are baked by
    `tools/bake_thin_plate.py`.

    Inside a section's measured angles the coefficients are its own, read at
    the Wagner-lagged ``alpha_e``; outside them, and under a leading-edge
    vortex, the separated plate, as for a `SectionPolar`.  ``w`` is the share
    of the separated plate.  Outside the measured Reynolds numbers the tables
    are held and the drag moves by the flat plate's friction.  No camber
    shift: the tables carry their own zero-lift angle.
    """
    from . import thin_plate_tables as T
    alpha, re = np.asarray(alpha, float), np.asarray(re, float)
    if _COMPILED is not None and alpha.ndim == 1:
        return _COMPILED.table_coefficients(alpha, re, ar, lev, alpha_e, camber, float(SectionPolar.PLATE_BY),
                                            float(SEPARATION_COMPLETE), CN_PLATE, CN_LEV)
    ae = alpha if alpha_e is None else np.asarray(alpha_e, float)
    camber = np.broadcast_to(np.asarray(camber, float), alpha.shape)
    lev = np.clip(lev, 0.0, 1.0)
    up = np.where(camber < 0.0, -1.0, 1.0)
    share = np.minimum(np.abs(camber) / T.CAMBER, 1.0)
    a, e = up * alpha, up * ae
    # the flat plate is odd: read on its positive side
    side = np.where(a < 0.0, -1.0, 1.0)
    cl0, cd0, w0 = _thin_plate(0, side * a, side * e, re)
    cl1, cd1, w1 = _thin_plate(1, a, e, re)
    k = 1.0 / (1.0 + 2.0 / np.maximum(ar, 0.5))
    cn = CN_PLATE + (CN_LEV - CN_PLATE) * lev
    sa, ca = np.sin(a), np.cos(a)
    cf = skin_friction_cd(re)
    off = cf - skin_friction_cd(np.clip(re, T.RE_NODES[0], T.RE_NODES[-1]))
    w0, w1 = w0 + (1.0 - w0) * lev, w1 + (1.0 - w1) * lev
    cl_a = (1.0 - w0) * k * side * cl0 + w0 * cn * sa * ca
    cl_b = (1.0 - w1) * k * cl1 + w1 * cn * sa * ca
    cd_a = (1.0 - w0) * (cd0 + off) + w0 * (cf + cn * sa * sa)
    cd_b = (1.0 - w1) * (cd1 + off) + w1 * (cf + cn * sa * sa)
    cl = up * ((1.0 - share) * cl_a + share * cl_b)
    cd = (1.0 - share) * cd_a + share * cd_b + cl * cl / (np.pi * 0.75 * np.maximum(ar, 0.5))
    return cl, cd, (1.0 - share) * w0 + share * w1


# --------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------


@dataclass
class FluidDiagnostics:
    """Per-step aggregates, recorded for observability and for scoring."""

    lift: float = 0.0
    drag: float = 0.0
    buoyancy: float = 0.0
    added_mass: float = 0.0
    max_submerged: float = 0.0
    mean_submerged: float = 0.0
    max_alpha: float = 0.0
    max_dynamic_pressure: float = 0.0
    #: Peak slamming force seen this step, N.  Water entry loads are a real
    #: structural sizing case and a real reason amphibious craft break.
    slam: float = 0.0
    #: True when the force limiter engaged, i.e. the state was already outside
    #: the range the quasi-steady model is valid over.
    clamped: bool = False


#: R.T. Jones's two-term approximation to Wagner's function,
#: ``phi(s) = 1 - A1 exp(-b1 s) - A2 exp(-b2 s)``, ``s`` in semichords of
#: travel (Jones 1940, NACA Report 681; constants as quoted by
#: arXiv:2104.15122).  An impulsively started plate carries half its
#: steady-state circulation at once and builds the rest over a few chords.
WAGNER_A = (0.165, 0.335)
WAGNER_B = (0.0455, 0.3)
#: The leading-edge vortex of a translating wing persists for about two chords
#: of travel after an impulsive start and is gone by about four (Dickinson &
#: Goetz 1993, J Exp Biol 174:45, as summarised in runs/_logs/
#: aero_literature_0923.md item 3: "~2 chords").  Reset at every reversal of
#: the chordwise flow, which is every half-stroke of a flapping wing.
LEV_TRAVEL = (2.0, 4.0)
#: A revolving wing keeps its LEV attached below a Rossby number of about 3
#: (Lentink & Dickinson 2009, J Exp Biol 212:2705: fly wings, Ro ~ 2.9, stable;
#: translating, Ro = infinity, not).  Where it is gone is not a published
#: threshold; 8 is a modelling choice recorded in MATH_AUDIT.
LEV_ROSSBY = (3.0, 8.0)


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def rossby_lev(U, chord, omega, s_hat):
    """LEV strength from the strip's own Rossby number, ``U / (|w_perp| c)``.

    ``w_perp`` is the strip's angular velocity less its pitch about the span:
    a strip revolving about a hinge at radius ``r`` has ``U = w r`` and so
    ``Ro = r / c``, the revolving-wing Rossby number; a translating strip has
    ``Ro`` infinite.
    """
    c = np.maximum(chord, 1e-6)
    w_perp = omega - np.einsum("ni,ni->n", omega, s_hat)[:, None] * s_hat
    ro = U / np.maximum(np.linalg.norm(w_perp, axis=1) * c, 1e-9)
    rlo, rhi = LEV_ROSSBY
    return 1.0 - _smoothstep((ro - rlo) / (rhi - rlo))


class UnsteadyState:
    """Per-strip history: Wagner lag and chords travelled since reversal.

    ``update`` returns ``(alpha_e, lev)``: the circulation-lagged incidence the
    attached branch uses, and the leading-edge-vortex strength -- the larger of
    the rotational (Rossby) and the delayed-stall (travel) mechanisms.
    """

    def __init__(self, n: int) -> None:
        self.x = np.zeros((2, n))
        self.s = np.zeros(n)
        self.rev = np.zeros(n, bool)
        self.primed = False

    def reset(self) -> None:
        self.x[:] = 0.0
        self.s[:] = 0.0
        self.rev[:] = False
        self.primed = False

    def update(self, alpha, rev, U, chord, omega, s_hat, dt):
        c = np.maximum(chord, 1e-6)
        if self.primed:
            flip = rev != self.rev
            self.x[:, flip] = 0.0
            self.s[flip] = 0.0
        self.rev = rev.copy()
        self.primed = True
        ds = U * dt / c                         # chords this step
        self.s += ds
        a1, a2 = WAGNER_A
        for i, b in enumerate(WAGNER_B):
            # exact for a step held constant over dt; semichords = 2 * chords
            self.x[i] += (alpha - self.x[i]) * (1.0 - np.exp(-b * 2.0 * ds))
        alpha_e = alpha * (1.0 - a1 - a2) + a1 * self.x[0] + a2 * self.x[1]
        lo, hi = LEV_TRAVEL
        lev_travel = 1.0 - _smoothstep((self.s - lo) / (hi - lo))
        return alpha_e, np.maximum(rossby_lev(U, chord, omega, s_hat), lev_travel)


class InducedFlow:
    """Momentum-theory downwash of a machine's lifting system, one vector.

    Glauert's actuator disc: the fluid through a disc of area ``A`` that
    carries force ``F`` is accelerated by ``w`` along ``-F`` with

        w |V + w| = |F| / (2 rho A)

    where ``V`` is the flow the disc sees.  In hover that is Rankine-Froude,
    ``w = sqrt(T / 2 rho A)``; in forward flight with ``A = pi b^2 / 4`` it is
    exactly lifting-line theory's induced angle ``CL / (pi AR)`` -- so one
    model covers both, and the strips then use the 2D lift slope and no
    separate induced drag (they would count it twice).  The disc spans the
    machine's tip-to-tip span, so a bilateral pair is one wing of the full
    aspect ratio (F-12) and not two halves.  MATH_AUDIT F-13.

    ``w`` follows its target with a first-order lag of one disc radius of
    travel, ``tau = (b/2) / |V + w|`` -- the wake has to convect away before
    the inflow it induces is established.  A modelling choice (Pitt-Peters is
    the rotorcraft form and its constant could not be confirmed), recorded in
    MATH_AUDIT.
    """

    #: Steps between updates.  The inflow's own time constant is one disc
    #: radius of travel, 100 ms or more, and the lag is integrated exactly over
    #: the interval, so updating every step (4 ms) bought nothing and cost
    #: 12 s of a 73 s batched evaluation with `machine_flow` (2026-09-26).
    UPDATE_EVERY = 4

    def __init__(self, span: float) -> None:
        self.span = float(max(span, 0.0))
        self.area = np.pi * self.span**2 / 4.0
        self.w = np.zeros(3)
        self._count = 0

    def due(self) -> bool:
        return self._count % self.UPDATE_EVERY == 0

    def tick(self) -> None:
        self._count += 1

    def reset(self) -> None:
        self.w[:] = 0.0
        self._count = 0

    def update(self, F: np.ndarray, V: np.ndarray, rho: float, dt: float) -> np.ndarray:
        T = float(np.linalg.norm(F))
        if self.area <= 1e-9 or T < 1e-9 or rho <= 0.0:
            target = np.zeros(3)
        else:
            f = F / T
            k = T / (2.0 * rho * self.area)
            v_par = float(V @ f)
            v_perp2 = float(V @ V) - v_par * v_par
            # w * sqrt(v_perp^2 + (v_par - w)^2) = k, by Newton inside a
            # bisection bracket (fixed-point iteration oscillates in hover; a
            # pure 48-step bisection in Python was 10 s of an 82 s evaluation).
            vp2 = max(v_perp2, 0.0)

            def g(x):
                sq = math.sqrt(vp2 + (v_par - x) ** 2)
                return x * sq - k, sq + x * (x - v_par) / max(sq, 1e-12)
            lo, hi = 0.0, max(1.0, math.sqrt(k)) * 4.0 + abs(v_par) + math.sqrt(vp2)
            while g(hi)[0] < 0.0:
                hi *= 2.0
            x = min(max(float(np.linalg.norm(self.w)), lo), hi) or 0.5 * hi
            for _ in range(60):
                gx, dg = g(x)
                if gx < 0.0:
                    lo = x
                else:
                    hi = x
                if hi - lo < 1e-12 * max(hi, 1.0):
                    break
                xn = x - gx / dg if dg > 0.0 else 0.5 * (lo + hi)
                x = xn if lo < xn < hi else 0.5 * (lo + hi)
            target = -f * x
        through = float(np.linalg.norm(V + target))
        tau = 0.5 * self.span / max(through, 0.05)
        self.w += (target - self.w) * (1.0 - np.exp(-dt / max(tau, 1e-6)))
        return self.w


#: The aspect ratio the strips are given when the inflow model is on: large
#: enough that ``2 pi / (1 + 2/AR)`` is the 2D slope and ``CL^2/(pi e AR)``
#: vanishes, because the downwash both stand in for is then in the flow.
INFLOW_AR = 1.0e6


def _wing_span(model, panels) -> float:
    """Tip-to-tip extent of the lifting strips at the model's rest pose."""
    import mujoco
    sel = panels.kind == WING
    if not np.any(sel):
        return 0.0
    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    R = d.xmat.reshape(-1, 3, 3)[panels.body_id[sel]]
    pos = d.xpos[panels.body_id[sel]] + np.einsum("nij,nj->ni", R, panels.pos_local[sel])
    diff = pos[:, None, :] - pos[None, :, :]
    return float(np.sqrt((diff ** 2).sum(-1)).max())


def machine_flow(model, data, medium, t: float) -> np.ndarray:
    """The flow the machine's root body sees: medium velocity minus its own."""
    import mujoco
    v = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, 1, v, 0)
    u = medium.flow_velocity(data.xipos[1:2], t)
    return np.asarray(u, float).reshape(-1, 3)[0] - v[3:]


class ImplicitAeroDamping:
    """Lift and drag made implicit by splitting their damping off.

    Lift and drag go into ``xfrc_applied`` and are integrated explicitly; added
    mass goes into the mass matrix and is implicit.  An explicit damping force
    ``-b v`` on a body of inertia ``m`` is stable only while ``b dt / m`` stays
    below about two, and a wing strip in water has ``b`` of hundreds of N s/m on
    a few grams of spar.  What kept it stable was the isotropic added mass,
    about 2.8x too large (MATH_AUDIT F-03): correct it and eel and ray run away
    at dt = 0.004 (2026-09-23: 11,110 and 27,341 rad).

    The split: each step, project each strip's linearised damping onto the
    joints, ``B_kk = sum_i b_i |J_i e_k|^2``, put ``B_kk`` into MuJoCo's own
    ``dof_damping`` -- which ``implicitfast`` integrates implicitly -- and add
    ``+B_kk qdot_k`` back to ``qfrc_applied``.  At the current state the two
    cancel exactly, so the force the machine feels is unchanged; what changes is
    that the stiff part is integrated implicitly.  The price is an O(dt) lag in
    the damping force, the same order as the explicit scheme's own error.

    ``b_i`` bounds the strip's force derivative with respect to its own
    velocity.  For ``F = q S (CL l + CD d)``, a streamwise perturbation gives
    ``rho S U sqrt(CL^2 + CD^2) = 2|F|/U`` and a normal one adds the lift slope,
    ``q S CL_alpha / U``; the diagonal only, because MuJoCo's ``dof_damping`` is
    diagonal.
    """

    def __init__(self, model, medium=None, half_height=None) -> None:
        self.model = model
        self.base = model.dof_damping.copy()
        # What it needs to see a strip cross the free surface (`due`).
        self._medium = medium
        self._half = (None if half_height is None
                      else np.maximum(np.asarray(half_height, float), 1e-3))
        self._wet_ref: np.ndarray | None = None
        self._prev_pos: np.ndarray | None = None
        self._stale = False
        nb, nv = model.nbody, model.nv
        # anc[j, k]: dof k moves body j (k's body is j or one of j's ancestors).
        anc = np.zeros((nb, nv), bool)
        for j in range(nb):
            b = j
            while b > 0:
                anc[j, model.dof_bodyid == b] = True
                b = int(model.body_parentid[b])
        # Articulated joints only.  The split adds dt*B of effective inertia
        # to first order, and on the free root that is 20-50% more pitch
        # inertia for a glider -- it broke the gannet's glide under the launch
        # scatter (sink 1.5 -> 10.5 m/s, 2026-09-26).  The instability the
        # split exists for is in light spars (b dt >> their mass), never in the
        # root, which is heavy and stable explicitly.
        free = np.zeros(nv, bool)
        for j in range(model.njnt):
            if model.jnt_type[j] == 0:                       # mjJNT_FREE
                a = model.jnt_dofadr[j]
                free[a:a + 6] = True
        anc[:, free] = False
        self.anc = anc
        self.last_b = np.zeros(nv)
        self._count = 0

    #: Steps between refreshes of B.  B is a stability bound, not a force: the
    #: explicit compensation uses this step's velocity, so the force at the
    #: current state is exact whatever B is.  Refreshing every step was 12 s of
    #: a 73 s batched evaluation (2026-09-26); every 4 steps (16 ms) is five or
    #: six refreshes per stroke of an 11 Hz gait.
    REFRESH_EVERY = 4

    def due(self) -> bool:
        """Whether this step recomputes B (callers skip forming ``b`` if not).

        Every `REFRESH_EVERY` steps, and also on any step where a strip is
        about to cross the free surface (ROADMAP AK).  B scales with density,
        so a B formed in air is about 1/800 of the one the same strips need in
        water, and on the cadence alone first contact could run up to three
        steps of water loads against it -- explicitly.  Measured on the ray
        entering nose-first at 8 m/s: a strut joint thrown to 100 rad/s by
        530 N m in two steps, a membrane whipped back out at 48 m/s, and a slam
        peak that ran 164-1732 kPa with the start height moved 0-6 cm, i.e.
        with which step of the cycle contact fell on
        (`experiments/ray_entry/phase.py`).
        """
        return self._stale or self._count % self.REFRESH_EVERY == 0

    def _wet(self, pos: np.ndarray, t: float) -> np.ndarray:
        """Strips with any part below the free surface."""
        return self._medium.depth(pos, t) > -self._half

    def reset(self) -> None:
        self.model.dof_damping[:] = self.base
        self.last_b[:] = 0.0
        self._count = 0
        self._wet_ref = None
        self._prev_pos = None
        self._stale = False

    def clear(self, data) -> None:
        """The step's damping with the split off: the dry model's own.  Called
        every step either way, because `dof_damping` has one owner that
        rewrites it and everyone else (jets) adds to what it wrote."""
        self.model.dof_damping[:] = self.base
        data.qfrc_applied[:] = 0.0

    def projected(self, data, pos, body_id, b) -> np.ndarray:
        """``B_k = sum_i b_i |lin_k + rot_k x r_i|^2`` over strips on bodies dof
        ``k`` moves, formed per body from the strips' moments,

            sum_i b_i |v + w x r_i|^2 = B0 |v|^2 + 2 B1 . (v x w) + w . B2 w,
            B0 = sum b,  B1 = sum b r,  B2 = sum b (|r|^2 I - r r^T),

        so the cost is bodies x dofs instead of strips x dofs.  The per-strip
        form with ``np.cross`` was 15 s of an 82 s batched evaluation
        (2026-09-26); this is the same number to rounding (`_projected_strips`).
        With the compiled step on, `fluid_jit._project` forms the same moments in a loop.
        """
        m = self.model
        if _COMPILED is not None:
            return _COMPILED._project(pos, body_id, m.body_rootid, data.subtree_com, data.cdof, self.anc, b)
        key = (id(body_id), len(body_id))
        if getattr(self, "_onehot_key", None) != key:
            # strips -> bodies, as a matrix: np.add.at was most of the cost
            S = np.zeros((m.nbody, len(body_id)))
            S[body_id, np.arange(len(body_id))] = 1.0
            self._onehot, self._onehot_key = S, key
            self._roots = m.body_rootid[body_id]
        S = self._onehot
        r = pos - data.subtree_com[self._roots]                  # (n, 3)
        rr = np.einsum("ni,ni->n", r, r)
        # b (|r|^2 I - r r^T), flattened to 9
        m9 = -(r[:, :, None] * r[:, None, :]).reshape(-1, 9)
        m9[:, [0, 4, 8]] += rr[:, None]
        agg = S @ np.concatenate([b[:, None], b[:, None] * r, b[:, None] * m9], axis=1)
        B0, B1, B2 = agg[:, 0], agg[:, 1:4], agg[:, 4:]
        rot = data.cdof[:, :3]                                    # (nv, 3)
        lin = data.cdof[:, 3:]
        lxw = np.stack([lin[:, 1] * rot[:, 2] - lin[:, 2] * rot[:, 1],
                        lin[:, 2] * rot[:, 0] - lin[:, 0] * rot[:, 2],
                        lin[:, 0] * rot[:, 1] - lin[:, 1] * rot[:, 0]], axis=1)
        ww = (rot[:, :, None] * rot[:, None, :]).reshape(-1, 9)  # (nv, 9)
        val = (B0[:, None] * (lin * lin).sum(1)[None, :]
               + 2.0 * (B1 @ lxw.T) + B2 @ ww.T)
        return (val * self.anc).sum(0)

    def _projected_strips(self, data, pos, body_id, b) -> np.ndarray:
        """The per-strip form `projected` replaces; kept as its reference."""
        root = self.model.body_rootid[body_id]
        r = pos - data.subtree_com[root]
        rot, lin = data.cdof[:, :3], data.cdof[:, 3:]
        u = lin[None, :, :] + np.cross(rot[None, :, :], r[:, None, :])
        return b @ (np.einsum("nkd,nkd->nk", u, u) * self.anc[body_id])

    def apply(self, data, pos: np.ndarray, body_id: np.ndarray, b, wet=None, ahead=None) -> None:
        """``pos`` (n, 3) world strip positions, ``b`` (n,) N s/m per strip --
        or None on a step that is not `due`, which reuses the last B.
        ``wet`` and ``ahead``: the two wet sets below when the caller has
        already formed them (the compiled step, `fluid_jit`)."""
        m = self.model
        if m.nv == 0:
            return
        if b is not None:
            self.last_b = self.projected(data, pos, body_id, b)
        if self._medium is not None and len(pos) == len(self._half):
            # Which strips are wet now, and which will be next step on this
            # step's motion; B is stale the moment either differs from the set
            # it was formed on, so the step that first wets a strip forms its
            # own.  Both paths call this every step with the strip positions,
            # so the batched one refreshes on the same steps.
            if wet is None:
                wet = self._wet(pos, data.time)
            if b is not None:
                self._wet_ref = wet
            if ahead is not None:
                pass
            elif self._prev_pos is not None and self._prev_pos.shape == pos.shape:
                ahead = self._wet(2.0 * pos - self._prev_pos,
                                  data.time + m.opt.timestep)
            else:
                ahead = wet
            self._stale = self._wet_ref is not None and bool(
                np.any(wet != self._wet_ref) or np.any(ahead != self._wet_ref))
            self._prev_pos = np.array(pos, float)
        self._count += 1
        B = self.last_b
        m.dof_damping[:] = self.base + B
        # It rewrites all of ``qfrc_applied`` every step, so a snapshot restore
        # or a reset between steps cannot leave a stale compensation behind;
        # jets and rotors, stepped after it, add to what it wrote.
        data.qfrc_applied[:] = B * data.qvel


def strip_damping(q, area, lift, drag, rho, aspect_ratio, is_wing,
                  lift_scale: float = 1.0) -> np.ndarray:
    """Per-strip damping bound ``b_i`` for `ImplicitAeroDamping`, N s/m.

    ``2|F_aero|/U + q S CL_alpha / U``, with ``|F_aero| = sqrt(L^2 + D^2)`` --
    the *velocity-dependent* force only (circulatory lift and drag, and a bluff
    body's drag).  Buoyancy does not depend on velocity and must not be in it:
    the first version used the whole strip force, and a floored ``U`` turned a
    resting medusa's buoyancy into 1e5 N s/m and ran it away (2026-09-23).  The
    lift slope is the attached-flow ``2 pi / (1 + 2/AR)`` on lifting strips.
    ``U`` is recovered from ``q`` and ``rho`` so both evaluation paths form it
    from what they already hold.  Every term scales as ``U``, so it goes to zero
    with the flow rather than blowing up.
    """
    U = np.sqrt(2.0 * np.maximum(q, 0.0) / np.maximum(rho, 1e-9))
    Us = np.maximum(U, 1e-3)
    # The slope term carries the same `lift_scale` the lift does: a bound on a
    # force the auditor has scaled to zero must be zero too.
    slope = np.where(is_wing, 2.0 * np.pi / (1.0 + 2.0 / np.maximum(aspect_ratio, 0.1)),
                     0.0) * lift_scale
    fa = np.sqrt(lift * lift + drag * drag)
    return np.where(U > 1e-3, (2.0 * fa + q * area * slope) / Us, 0.0)


def slam_mass(m_add, rho, chord, dr, is_wing, scale: float = 1.0) -> np.ndarray:
    """The entrained mass the slam diagnostic differences: a wing's *normal*
    value, ``rho pi c^2 / 4 dr``, whatever direction the flow comes from.

    Slam is a normal impact -- the load of a surface being wetted -- and the
    direction-dependent tensor (F-03) changes a wing's entrained mass every
    time the flow turns relative to it, i.e. every flap.  Differencing that
    read flapping in water as slamming: the ray's nose-first entry swung between
    19 and 730 kPa with configuration (2026-09-26).  Bluff elements keep their
    own value.
    """
    return np.where(is_wing, rho * np.pi * chord**2 * 0.25 * dr * scale, m_add)


def finish_bodies(fb: np.ndarray, fsum_b: np.ndarray, m_body: np.ndarray,
                  limit: float) -> bool:
    """Per-machine limiter and weight cancellation, in place on ``fb`` (nb, 6).

    The limiter is a last resort: the quasi-steady model is only valid for
    states a real machine could be in, and once a candidate is tumbling at
    50 m/s the forces can be arbitrarily large.  It bounds the machine's total
    fluid load, ``sum |F_i|``, by ``limit`` (60x its dry weight) and scales
    every strip by the same factor, so the distribution of load -- and hence
    the moments -- is kept.  It was a bound *per strip* until 2026-09-23, so a
    200-strip machine could carry 200x the stated bound and a clamped machine
    had its load redistributed toward its weakest strips (MATH_AUDIT F-04).

    Then the weight MuJoCo applies to the entrained fluid is cancelled at each
    body's centre of mass (F-14).  Returns whether the limiter bound.
    """
    total = float(fsum_b.sum())
    clamped = total > limit
    if clamped:
        fb *= limit / total
    fb[:, 2] += m_body * GRAVITY
    return clamped


def entrainment_reaction(fb: np.ndarray, m_new: np.ndarray, m_old: np.ndarray,
                         lever2: np.ndarray, vel: np.ndarray, h: float) -> None:
    """The ``-dm/dt v`` half of ``F = -d(m_a v)/dt``, added in place to ``fb``
    (nb, 6: world force, world torque).  ROADMAP AK.

    The added mass is folded into the mass matrix, and MuJoCo keeps ``qvel``
    when the mass matrix changes.  That supplies ``-m_a dv/dt`` and nothing
    else: a body that entrains ``dm`` of water in a step carries it off at its
    own velocity, so ``dm v`` of momentum appears with no reaction on the body.
    Once a heavy membrane (tens of kilograms of entrained water on 0.2 kg of
    structure) is moving, its joints hand that momentum to the hull.  Measured
    on the ray entering nose-first at 8 m/s: the hull *accelerated* to 21.9 m/s
    downward in water while the net fluid force on it pointed up
    (`experiments/ray_entry/probe.py`, `plunge.py`).

    The impulse ``-dm v`` over one step conserves the momentum of body plus
    entrained water exactly -- ``v' = v m_old / m_new`` -- so it can slow a body
    and never speed one up.  Only growth is reacted.  Mass that is shed (a
    strip drying, or the tensor's projection turning away from the normal)
    leaves at the body's velocity and takes its momentum with it, which is what
    keeping ``qvel`` already does; reacting ``-dm v`` there instead would *push*
    a surfacing body out of the water by an amount set by the density blend,
    and every flap whose projection turns away from the normal.  Measured: the
    two-sided form ran the eel to 1.1e6 m/s in water within 6 s
    (`experiments/ray_entry/swim.py`, patched).  One-sided, the beetle's peak
    speed from the water spawn falls from 4.70 to 0.43 m/s and the eel's from
    3.78 to 0.63: that much of their swimming was the momentum this creates.
    The rotational entry is the same statement for ``dm * lever2``, the
    isotropic inertia `_publish_inertia` adds.  ``vel`` is (nb, 6), angular then
    linear, world frame, at each body's centre of mass.
    """
    dm = np.maximum(np.asarray(m_new, float) - np.asarray(m_old, float), 0.0) / h
    fb[:, :3] -= dm[:, None] * vel[:, 3:]
    fb[:, 3:] -= (dm * lever2)[:, None] * vel[:, :3]


class FluidSolver:
    """Applies blade-element fluid loads to a MuJoCo model each step.

    Usage::

        solver = FluidSolver(model, panels, medium)
        while stepping:
            solver.apply(data, t)
            mujoco.mj_step(model, data)
    """

    def __init__(
        self,
        model,
        panels: PanelSet,
        medium: MediumField,
        *,
        c_rot: float | None = None,
        added_mass_scale: float = 1.0,
        cd_scale: float = 1.0,
        lift_scale: float = 1.0,
        disc_span: float | None = None,
    ) -> None:
        self.model = model
        self.panels = panels
        self.medium = medium
        self.added_mass_scale = added_mass_scale
        # Deliberate handles for the auditor to move.  A design that only works
        # at one exact value of a coefficient has found a hole in the model, and
        # the only way to find that out is to move the coefficient.
        self.cd_scale = cd_scale
        self.lift_scale = lift_scale
        # Kramer rotational circulation coefficient, pi * (0.75 - x0).
        self.c_rot = (
            np.pi * (0.75 - panels.pitch_axis) if c_rot is None else np.full(panels.n, c_rot)
        )
        # Dry inertial properties, kept so the added-mass augmentation below can
        # be recomputed from scratch each step rather than accumulating.
        self._dry_mass = model.body_mass.copy()
        self._dry_inertia = model.body_inertia.copy()
        # Mean squared lever arm of each body's panels about its CoM, used to
        # turn translational added mass into added rotational inertia.
        self._lever2 = np.zeros(model.nbody)
        for b in np.unique(panels.body_id):
            sel = panels.body_id == b
            r = panels.pos_local[sel] - model.body_ipos[b]
            self._lever2[b] = float(np.mean(np.sum(r**2, axis=1)))

        # Whether this model needs MuJoCo's derived constants rebuilt after the
        # mass edit below.
        #
        # `body_mass` is an input to `cinert`, which `mj_crb` turns into the
        # mass matrix -- except for bodies MuJoCo has marked `simple`, whose
        # DOFs take their mass from `dof_M0`, a constant computed when the
        # model was compiled.  A body is simple when nothing is jointed to it,
        # which for this project means a machine with no actuated degrees of
        # freedom: exactly the degenerate designs the search keeps producing.
        # For those, writing into `body_mass` updated `cinert` and never
        # reached `M`, so the machine swam with none of its entrained water --
        # measured at +32.20 kg bookkept against +0.00 kg applied.
        #
        # `mj_setConst` rebuilds `dof_M0` and the other derived constants, and
        # costs 1.8 us with a reused scratch.  It is gated on detection because
        # no panel-carrying body of any seed plan is simple, so a real machine
        # pays nothing: it is only the jointless case that needs it.
        #
        # The scratch `MjData` is not optional.  `mj_setConst(model, data)`
        # leaves `data` at `qpos0` -- it resets the simulation state -- so it
        # must be handed a throwaway.
        self._needs_const = bool(
            len(panels.body_id)
            and np.any(model.body_simple[np.unique(panels.body_id)])
        )
        self._const_scratch = None

        # Previous normal velocity and added mass, for the slam *diagnostic*.
        self._prev_vn = np.zeros(panels.n)
        self._prev_ma = np.zeros(panels.n)
        self._prev_t = None
        # The added-mass term is a backward difference, so it has no valid value
        # on the first call.  Without this flag the very first step reports
        # d(m*v)/dt = (m*v - 0)/dt, which for a wing already moving at 10 m/s is
        # an impulse an order of magnitude larger than the real lift -- injected
        # once at the start of every episode, exactly where it does most damage.
        self._primed = False
        self.diag = FluidDiagnostics()
        # Opt-in state recording for the wake visualiser.  Off by default: the
        # search loop calls apply() millions of times and should not pay to
        # record anything nobody reads.
        #: Apply the wing's full added-mass tensor rather than the plate's
        #: normal entry in every direction.  **Off**: it is correct and the
        #: solver does not survive it at this timestep.  See MATH_AUDIT F-03
        #: and `experiments/wing_added_mass`.
        #: **On since 2026-09-23**, with `implicit_damping`: the pair closes
        #: F-03.  Measured at dt = 0.004, largest joint angle over 5 s, driven:
        #: tensor with explicit lift/drag ran ray to 7,282 rad (27,341 before
        #: the lever-arm fix); with the split every plan stays under 2.8 rad in
        #: air and 2.3 in water (`experiments/flight_audit/stability_probe.py`).
        self.wing_added_mass_tensor = True
        #: Lift and drag damping integrated implicitly (`ImplicitAeroDamping`).
        self.implicit_damping = True
        #: A wing strip's pitching moment (`chordwise_cop`): its lift and drag
        #: act at a centre of pressure that moves aft as the flow separates,
        #: and its rotation about the quarter chord is damped (Wang, Goosen &
        #: van Keulen, JFM 2016, eqs 15-18).  ``None`` (the default, and every
        #: stored score) puts the whole load at the quarter chord; "plate" or
        #: "insect" names the separated law.  Numpy path only: the Mojo kernel
        #: has no counterpart.  It matters only where a pitch hinge is free
        #: (experiments/flapper, PREREG_L1h_cop.md).
        self.cop_law: str | None = None
        #: A cambered strip's own pitching moment about its quarter chord, which
        #: the strip model otherwise leaves out: thin-airfoil theory's
        #: ``Cm = -pi f`` for a parabolic arc of camber ``f`` (nose down, i.e.
        #: the leading edge the flow meets turns towards the concave side),
        #: while the flow is attached; it goes with the stall weight and the
        #: leading-edge vortex as the quarter-chord centre of pressure does.
        #: Off by default (every stored score).  Numpy path only.  It matters
        #: where a wing's twist or feather is free or its drive is being sized
        #: (experiments/flapper, PREREG_W7_twistmech.md).
        self.camber_moment: bool = False
        #: The default law's stall, for strips with no measured section.
        #: "legacy" (the default, every stored score, and what the Mojo kernel
        #: and the device path mirror): 11 deg times a Reynolds factor and thin-
        #: airfoil theory's full camber lift, neither right for a thin plate at
        #: Re 1e4-3e5.  "plate": the lift limit, plateau and Reynolds-dependent
        #: camber lift of `plate_lift_limit` and `camber_lift_factor` (repair
        #: R1, experiments/physics_extremes/RESULT_R1_stall.md).  Numpy path
        #: only until the mirrors carry it.
        self.stall_law: str = DEFAULT_STALL_LAW
        #: A measured section (`SectionPolar`) for every wing strip whose
        #: ``camber`` is not zero; the camber's sign says which side is the
        #: section's upper one, and its size is not used (the table has the
        #: section's own zero-lift angle).  Flow over the trailing edge and
        #: strips with no camber keep the default law.  ``None`` (the default,
        #: and every stored score): the default law everywhere.  Numpy path
        #: only (experiments/flapper, PREREG_W3_section.md).
        self.section: SectionPolar | None = None
        #: React the entrainment of added mass, ``-dm/dt v`` (`entrainment_reaction`,
        #: ROADMAP AK).  Off, the mass matrix creates ``dm v`` of momentum every
        #: step the added mass grows.  ``"wetting"`` (opt-in, numpy path only)
        #: reacts only the growth that comes from a strip's density rising --
        #: water arriving -- and not the growth of a wing's tensor projection
        #: as the flow turns.  The projection is a function of the velocity, so
        #: its ``dm/dt`` is an acceleration fed back explicitly: under a stiffly
        #: driven wing in water it diverges (experiments/flapper,
        #: PREREG_S1_entrainment.md).
        self.entrainment: bool | str = True
        self._prev_mbody: np.ndarray | None = None
        self._prev_rho: np.ndarray | None = None
        self._damping = ImplicitAeroDamping(model, medium, panels.half_height)
        #: Wagner lag and the LEV's travel/Rossby history (F-02, F-13).
        self.unsteady = True
        self._unsteady = UnsteadyState(panels.n)
        #: Momentum-theory inflow over the machine's span (F-12, F-13).  With
        #: it on, strips use the 2D lift slope and no separate induced drag.
        self.inflow = True
        if disc_span is None:
            disc_span = _wing_span(model, panels)
        self._inflow = InducedFlow(disc_span)
        # The machine's own aspect ratio, tip-to-tip span squared over its
        # lifting area -- what a steady, lifting-line reading of the same
        # inflow gives, and what `steady()` measurements use.
        s_wing = float(panels.area[panels.kind == WING].sum()) if panels.n else 0.0
        self._machine_ar = (disc_span**2 / s_wing) if (disc_span > 0 and s_wing > 0) else None
        #: Quasi-static evaluation: see `steady`.
        self.quasi_static = False
        if self._inflow.area <= 1e-9:
            # A lifting system with no span -- a single strip, or none -- has
            # no disc to put momentum through; it keeps the finite-wing model.
            self.inflow = False
        self.record_state = False
        self.last_state: dict | None = None
        # Scratch buffers reused every step.
        self._nbody = model.nbody
        self._vel6 = np.zeros(6)
        self._bodies = np.unique(panels.body_id)
        # The panel set whose arrays `_compiled_ready` has checked.
        self.jit_steps = 0
        self.numpy_steps = 0
        self._jit_panels = None
        self._jit_pows = None

    def _publish_inertia(self, mass: np.ndarray, inertia: np.ndarray) -> None:
        """Write the augmented inertia into the model so the solver uses it.

        The write is the easy half.  The other half is making sure MuJoCo
        derives the mass matrix from it -- see `_needs_const` in `__init__`.
        """
        self.model.body_mass[:] = mass
        self.model.body_inertia[:] = inertia
        if self._needs_const:
            import mujoco

            if self._const_scratch is None:
                self._const_scratch = mujoco.MjData(self.model)
            mujoco.mj_setConst(self.model, self._const_scratch)

    def steady(self):
        """Context for quasi-static probes (trim, lift and thrust margins).

        They pose the machine, reset the solver and read one step's forces, so
        a history means nothing to them: the Wagner lag would restart at half
        circulation and every pose would be "just reversed" with a fresh LEV.
        Inside it the incidence is not lagged, the LEV comes from the steady
        (Rossby) mechanism alone, and the downwash is the steady lifting-line
        one -- the machine's tip-to-tip aspect ratio -- instead of the lagged
        inflow.
        """
        import contextlib

        @contextlib.contextmanager
        def _cm():
            was = self.quasi_static
            self.quasi_static = True
            try:
                yield self
            finally:
                self.quasi_static = was
        return _cm()

    def reset(self) -> None:
        self._prev_vn[:] = 0.0
        self._prev_ma[:] = 0.0
        self._prev_t = None
        self._primed = False
        # Restore dry inertia: leaving a previous episode's entrained water in
        # the mass matrix would silently make the next episode heavier.
        self._publish_inertia(self._dry_mass, self._dry_inertia)
        self._damping.reset()
        self._unsteady.reset()
        self._inflow.reset()
        # A body placed in water is placed with its water: a reset is not an
        # entrainment event, so the first step after it reacts nothing.
        self._prev_mbody = None
        self._prev_rho = None
        self.diag = FluidDiagnostics()

    # ---------------------------------------------------- the compiled step

    def execution_stats(self) -> dict:
        """Cumulative dispatch counts. An optional compiled table is not a full step."""
        import os
        reason = None
        if _COMPILED is None:
            reason = "disabled_or_unavailable"
        elif self.record_state:
            reason = "record_state"
        elif getattr(getattr(self.medium, "sea_state", None), "amplitude", 0) > 0:
            reason = "waves"
        return dict(requested=os.environ.get("DYTISCIDAE_FLUID_JIT", "1") != "0",
                    loaded=_COMPILED is not None, current_fallback=reason,
                    compiled_steps=self.jit_steps, numpy_steps=self.numpy_steps)

    def _compiled_ready(self) -> bool:
        """Whether this call can go through `fluid_jit._apply`.  What the
        kernel does not carry stays on the numpy path below: a free surface
        with waves or a medium of another class, ``record_state``, a law name
        the kernel has no branch for (the numpy code raises or defaults as it
        always did), panels that are not float64."""
        if self.record_state or self.stall_law not in _JIT_LAW or self.cop_law not in _JIT_COP:
            return False
        md = self.medium
        if type(md) is not MediumField or type(md.sea_state) is not SeaState or md.sea_state.amplitude > 0.0:
            return False
        if self.section is not None and type(self.section) is not SectionPolar:
            return False
        dm = self._damping
        p = self.panels
        if dm._medium is not md or dm._half is None or len(dm._half) != p.n:
            return False
        if self._jit_panels is not p:
            f8 = np.dtype(np.float64)
            arrays = (p.pos_local, p.span_local, p.chord_local, p.normal_local, p.chord, p.dr, p.area,
                      p.volume, p.volume_buoyant, p.half_height, p.aspect_ratio, p.cd_bluff, p.ext_local,
                      p.camber, self.c_rot, self._dry_mass, self._dry_inertia, self._lever2)
            if any(not isinstance(a, np.ndarray) or a.dtype != f8 for a in arrays):
                return False
            if not all(np.issubdtype(a.dtype, np.integer) for a in (p.body_id, p.kind)):
                return False
            self._jit_panels = p
            self._jit_pows = np.full((p.n, 3), np.nan)
        return True

    def _apply_compiled(self, data, t: float) -> FluidDiagnostics:
        """`apply` with its per-strip arithmetic in `fluid_jit._apply`: the
        same state in the same attributes, so the switch can change between
        two steps.  The numpy body of `apply` is the reference
        (`tests/test_fluid_jit.py`)."""
        J = _COMPILED
        p = self.panels
        model = self.model
        dt = model.opt.timestep if self._prev_t is None else max(t - self._prev_t, 1e-6)
        self._prev_t = t

        md = self.medium
        live = not self.quasi_static
        live_inflow = self.inflow and live
        unsteady = self.unsteady and live
        un, dm, infl = self._unsteady, self._damping, self._inflow
        if live_inflow:
            ar_mode = 0
        elif self._machine_ar is not None:
            ar_mode = 1
        else:
            ar_mode = 2
        ent = self.entrainment
        entrain = 0 if (not ent or not live) else (2 if ent == "wetting" else 1)
        damp_due = bool(self.implicit_damping and dm.due())
        prev_rho, prev_mbody, prev_pos = self._prev_rho, self._prev_mbody, dm._prev_pos
        has_pos = prev_pos is not None and prev_pos.shape == (p.n, 3)
        # the inflow's own update runs inside the kernel when it is this
        # module's `InducedFlow` and the model has a root body to read
        inflow_due = bool(live_inflow and infl.due())
        inflow_inside = inflow_due and type(infl) is InducedFlow and self._nbody > 1
        (pos, rev, rho, vn, m_s, m_body, mass, inertia, fb, strip_b, wet, ahead, f_wing, rho_wing,
         wing_any, dg, clamped) = J._apply(
            data.xpos, data.xmat, data.xipos, data.cvel, data.subtree_com, model.body_rootid, self._bodies,
            self._jit_pows, p.body_id, p.kind, p.pos_local, p.span_local,
            p.chord_local, p.normal_local, p.chord, p.dr, p.area, p.volume, p.volume_buoyant,
            p.half_height, p.aspect_ratio, p.cd_bluff, p.ext_local, p.camber, self.c_rot,
            self._dry_mass, self._dry_inertia, self._lever2,
            un.x, un.s, un.rev, self._prev_ma,
            self._prev_ma if prev_rho is None else prev_rho,
            self._lever2 if prev_mbody is None else prev_mbody,
            prev_pos if has_pos else p.pos_local, dm._half, infl.w, md.wind, md.current,
            float(dt), float(model.opt.timestep), float(md.air.rho), float(md.water.rho), float(md.air.mu),
            float(md.water.mu), float(self.added_mass_scale), float(self.cd_scale), float(self.lift_scale),
            0.0 if self._machine_ar is None else float(self._machine_ar),
            _JIT_LAW[self.stall_law], _JIT_COP[self.cop_law], ar_mode, entrain,
            self.section is not None, bool(self.camber_moment), bool(unsteady), bool(un.primed),
            bool(live_inflow), bool(self.wing_added_mass_tensor), bool(self._primed), damp_due,
            prev_rho is not None, prev_mbody is not None, has_pos,
            inflow_inside, float(dt * InducedFlow.UPDATE_EVERY), infl.span, float(infl.area), 2.0,
            _jit_constants(), *J._TAB, *J.pack_section(self.section))
        if unsteady:
            un.rev = rev
            un.primed = True
        if live_inflow:
            if inflow_due and not inflow_inside:
                infl.update(f_wing, machine_flow(model, data, md, t), float(rho_wing) if wing_any else 0.0,
                            dt * InducedFlow.UPDATE_EVERY)
            infl.tick()
        self._publish_inertia(mass, inertia)
        self._primed = True
        self._prev_vn = vn
        self._prev_ma = m_s
        if self.implicit_damping:
            dm.apply(data, pos, p.body_id, strip_b if damp_due else None, wet, ahead)
        else:
            dm.clear(data)
        if clamped:
            self.diag.clamped = True
        if entrain:
            if entrain == 2:
                self._prev_rho = rho
            self._prev_mbody = m_body
        data.xfrc_applied[:] += fb

        d = self.diag
        (d.lift, d.drag, d.buoyancy, d.added_mass, d.max_submerged, d.mean_submerged, d.max_alpha,
         d.max_dynamic_pressure, d.slam) = dg.tolist()
        return d

    # ------------------------------------------------------------------ step

    def apply(self, data, t: float) -> FluidDiagnostics:
        """Compute and accumulate fluid loads into ``data.xfrc_applied``."""
        import mujoco

        p = self.panels
        if p.n == 0:
            return self.diag
        if _COMPILED is not None and self._compiled_ready():
            self.jit_steps += 1
            return self._apply_compiled(data, t)
        self.numpy_steps += 1

        dt = self.model.opt.timestep if self._prev_t is None else max(t - self._prev_t, 1e-6)
        self._prev_t = t

        # --- kinematics ---------------------------------------------------
        xpos = data.xpos  # (nbody, 3) body frame origin
        xmat = data.xmat.reshape(-1, 3, 3)  # (nbody, 3, 3) body -> world
        xipos = data.xipos  # (nbody, 3) body CoM

        R = xmat[p.body_id]  # (N, 3, 3)
        pos = xpos[p.body_id] + np.einsum("nij,nj->ni", R, p.pos_local)
        s_hat = np.einsum("nij,nj->ni", R, p.span_local)
        c_hat = np.einsum("nij,nj->ni", R, p.chord_local)
        n_hat = np.einsum("nij,nj->ni", R, p.normal_local)

        # Body 6D velocities, world frame.  The linear part is the velocity of
        # the body's *centre of mass* (``xipos``), not of its frame origin:
        # mj_objectVelocity on mjOBJ_BODY reports the inertial frame, which is
        # what ``batchroll`` has said since it was written.  The lever arm
        # below was measured from ``xpos`` until 2026-09-23, so a wing hinged
        # at its root had every strip moving as if the hinge were at the wing's
        # centre of mass as well -- flapping strip speeds came out 1.8-3.6x too
        # high in U^2 S.  See ROADMAP "Why nothing flies, measured a third
        # time".
        #
        # Reading ``data.cvel`` directly and vectorising this looks tempting,
        # but its linear component is referenced to a com-based frame whose
        # origin is not the body frame origin; reconstructing element velocity
        # from it disagreed with mj_objectVelocity by ~0.5 m/s in testing, and
        # profiling showed this loop is not the bottleneck anyway (the step cost
        # is dominated by mj_step itself).  Correct and adequate beats clever.
        vel = np.zeros((self._nbody, 6))
        for b in self._bodies:
            mujoco.mj_objectVelocity(
                self.model, data, mujoco.mjtObj.mjOBJ_BODY, int(b), self._vel6, 0
            )
            vel[b] = self._vel6
        omega = vel[p.body_id, :3]
        v_org = vel[p.body_id, 3:]
        v_elem = v_org + _cross3(omega, pos - xipos[p.body_id])

        # --- medium -------------------------------------------------------
        rho, mu, subf = self.medium.properties(pos, p.half_height, t)
        u_flow = self.medium.flow_velocity(pos, t)
        is_wing = p.kind == WING
        live_inflow = self.inflow and not self.quasi_static
        if live_inflow:
            u_flow = u_flow + np.where(is_wing[:, None], self._inflow.w[None, :], 0.0)
        v_rel = u_flow - v_elem

        # --- strip theory -------------------------------------------------
        v_span = np.einsum("ni,ni->n", v_rel, s_hat)[:, None] * s_hat
        v_2d = v_rel - v_span
        U = np.linalg.norm(v_2d, axis=1)
        U_safe = np.maximum(U, 1e-6)
        d_hat = v_2d / U_safe[:, None]

        q = 0.5 * rho * U**2
        re = rho * U * p.chord / np.maximum(mu, 1e-12)

        cos_a = np.einsum("ni,ni->n", v_2d, c_hat) / U_safe
        sin_a = np.einsum("ni,ni->n", v_2d, n_hat) / U_safe
        # Fold into [-pi/2, pi/2] by a *shift* of pi, not a mirror.  Flow
        # arriving over the trailing edge sees the section rotated half a turn:
        # 171 deg of incidence is -9 deg with the old trailing edge leading,
        # and the lift axis ``s x d`` has flipped with the flow, so the force
        # reverses as it physically must -- a plate swept back and forth at a
        # fixed pitch pushes up one way and down the other.  The mirror this
        # replaced, ``atan2(sin, |cos|)``, sent 171 deg to +9 and gave the same
        # force in both directions (+-10 m/s at 10 deg: equal lift), which paid
        # every reversing stroke for lift it cannot make.
        rev = cos_a < 0.0
        alpha = np.arctan2(sin_a, np.where(rev, -cos_a, cos_a) + 1e-12)
        alpha = np.where(rev, -alpha, alpha)
        # Camber shifts the zero-lift angle.  Thin-airfoil theory gives
        # alpha_0 = -2 f/c for a parabolic arc, so a section with 6% camber
        # still lifts at 7 degrees *below* geometric zero.  Without this a wing
        # can only lift by being pitched, which is why every design in this
        # project trimmed at an absurd attitude or not at all.  Reversed flow
        # sees the arc from its other end: the arc is fore-aft symmetric, so
        # it still lifts toward its convex side, which is the opposite sign on
        # the flipped lift axis.
        arc = np.where(rev, -p.camber, p.camber)
        law = self.stall_law
        if law == "table":
            shift = np.zeros(p.n)        # the measured tables carry their own zero-lift angle
        else:
            shift = 2.0 * arc * (camber_lift_factor(re) if law == "plate" else 1.0)
        on_sec = None
        if self.section is not None:
            # A measured section carries its own zero-lift angle.
            on_sec = is_wing & (p.camber != 0.0) & ~rev
            shift = np.where(on_sec, 0.0, shift)
        alpha = alpha + shift

        # Angular rate about the span axis: the strip's *pitch* rate, which the
        # Kramer rotational force below wants.  It used to index the LEV as
        # well (F-02); the LEV now comes from `UnsteadyState`.
        omega_s = np.einsum("ni,ni->n", omega, s_hat)
        if self.unsteady and not self.quasi_static:
            alpha_e, lev = self._unsteady.update(alpha, rev, U, p.chord, omega, s_hat, dt)
        else:
            alpha_e, lev = alpha, rossby_lev(U, p.chord, omega, s_hat)
        if live_inflow:
            ar_eff = np.full(p.n, INFLOW_AR)
        elif self._machine_ar is not None:
            ar_eff = np.full(p.n, self._machine_ar)
        else:
            ar_eff = p.aspect_ratio

        lift_axis = _cross3(s_hat, d_hat)
        lift_axis /= np.maximum(np.linalg.norm(lift_axis, axis=1, keepdims=True), 1e-12)

        F = np.zeros((p.n, 3))

        # Circulatory lift and drag, on the lifting strips only.
        if law == "table":
            cl, cd, _ = table_coefficients(alpha, re, ar_eff, lev, alpha_e, arc)
            cl, cd = np.where(is_wing, cl, 0.0), np.where(is_wing, cd, 0.0)
        else:
            cl = np.where(
                is_wing,
                lift_coefficient(alpha, re, ar_eff, lev, alpha_e, arc, law),
                0.0)
            cd = np.where(is_wing, drag_coefficient(alpha, re, ar_eff, cl, lev, arc, law), 0.0)
        if on_sec is not None and on_sec.any():
            up = np.sign(p.camber)
            cl_s, cd_s = self.section.coefficients(up * alpha, re, ar_eff, lev, up * alpha_e)
            cl = np.where(on_sec, up * cl_s, cl)
            cd = np.where(on_sec, cd_s, cd)
        L = q * p.area * cl * self.lift_scale
        D = q * p.area * cd * self.cd_scale
        F += L[:, None] * lift_axis + D[:, None] * d_hat
        F_circ = F.copy() if self.cop_law is not None else None
        tau_cm = None
        if self.camber_moment:
            # n = s x c, so c x n = s: about +s the edge the flow meets turns
            # away from +n, which is nose down for an arc convex towards +n
            # (camber > 0, flow over the leading edge).
            _, w_st = _stall(alpha, re, arc, ar_eff, law)
            tau_cm = np.where(is_wing, (1.0 - w_st) * (1.0 - lev) * np.pi * arc * q * p.chord * p.area,
                              0.0)[:, None] * s_hat

        # --- bluff-body drag ------------------------------------------------
        # Strip theory is wrong for a volume, and it was wrong here in a way
        # that mattered: the spanwise component of the flow was projected out
        # before the drag was formed, so a hull travelling nose-first along its
        # own axis felt *no* pressure drag at all.  A design could therefore
        # make its body arbitrarily long and pay nothing for it, and the search
        # duly produced long thin things.
        #
        # A volume is instead given the projected area of its own bounding box
        # against the true relative flow,
        #
        #     A(d) = |d.s| ey ez + |d.c| ex ez + |d.n| ex ey
        #
        # which is exact for a box, within a few percent for an ellipsoid, and
        # -- the point of it -- orientation dependent.  A slender chunk now
        # presents little area nose-on and a lot broadside, so elongation costs
        # what it should and the shape the CPPN generated reaches the dynamics
        # instead of stopping at the mass matrix.
        # The force is *not* aligned with the flow, and that omission was the
        # bigger half.  A body at incidence is loaded mainly by the component of
        # the stream across its own axis, and that load acts normal to the axis,
        # not downstream.  Resolving it that way -- Munk's slender-body result
        # with Allen and Perkins' cross-flow correction, the standard missile
        # aerodynamics treatment -- gives a body three things it did not have:
        #
        #   * lift.  A tapered hull at 15 degrees generates a force component
        #     perpendicular to the freestream.  Without it, only the surfaces
        #     could ever hold a machine up, and the search had no reason to
        #     shape a body for flight at all -- a lifting body was unreachable.
        #   * a pitching moment.  The normal force acts at each slice, so a body
        #     fat forward and fine aft is unstable and one fat aft is stable.
        #     This is what makes a tail a tail; before, a tail was drag.
        #   * a reason to point where it is going.  Cross-flow load exceeds
        #     axial load for anything slender, so flying sideways is expensive,
        #     which is the whole basis of weathercock stability.
        n_bluff = int((~is_wing).sum())
        # The full (not strip-projected) relative flow direction, for every
        # element.  Hoisted out of the bluff branch because the added-mass
        # tensor below needs it for wings too; the values are unchanged.
        U_full = np.linalg.norm(v_rel, axis=1)
        U_full_safe = np.maximum(U_full, 1e-6)
        d_full = v_rel / U_full_safe[:, None]
        if n_bluff:
            b = ~is_wing
            ex, ey, ez = p.ext_local[:, 0], p.ext_local[:, 1], p.ext_local[:, 2]

            # Split the stream into flow along the element's own long axis and
            # flow across it.  ``s_hat`` is that axis: for a body slice it is
            # the part's centreline, which is the axis the shape is built about.
            v_ax = np.einsum("ni,ni->n", v_rel, s_hat)
            v_axial = v_ax[:, None] * s_hat
            v_cross = v_rel - v_axial
            u_cross = np.linalg.norm(v_cross, axis=1)
            d_cross = v_cross / np.maximum(u_cross, 1e-9)[:, None]

            # Axial: base pressure over the frontal area plus friction over the
            # wetted area.  Slender bodies are cheap this way round, which is
            # the point of being slender.
            wetted = 2.0 * (ex * ey + ey * ez + ex * ez)
            re_b = rho * np.abs(v_ax) * ex / np.maximum(mu, 1e-12)
            f_axial = self.cd_scale * (
                0.5 * rho * np.abs(v_ax) * v_ax
                * (p.cd_bluff * ey * ez + skin_friction_cd(re_b) * wetted)
            )

            # Cross-flow: the side area presented to the cross component, with a
            # blunt-body coefficient.  1.1 is the standard cross-flow drag of a
            # circular cylinder at the Reynolds numbers this machine lives at,
            # and it is a genuinely different number from the streamwise cd --
            # using one coefficient for both is what collapses the force back
            # onto the flow direction and loses the lift.
            pc = np.abs(np.einsum("ni,ni->n", d_cross, c_hat))
            pn = np.abs(np.einsum("ni,ni->n", d_cross, n_hat))
            a_side = pc * ex * ez + pn * ex * ey
            f_cross = self.cd_scale * 0.5 * rho * u_cross**2 * CD_CROSSFLOW * a_side

            # Both act *along* the relative flow, as the wing branch's drag
            # does: ``v_rel`` is the fluid's velocity seen from the body, so a
            # resistive force pushes the body the way the fluid is going.
            # ``f_axial`` carries its own sign through ``|v_ax| v_ax``.
            F_b = f_axial[:, None] * s_hat + f_cross[:, None] * d_cross
            F += np.where(b[:, None], F_b, 0.0)
            D_b = np.where(b, np.abs(f_axial) + f_cross, 0.0)
            D = D + D_b

        # Rotational (Kramer) circulation: the force generated by a strip that
        # is pitching while translating.  This is what lets an insect wing
        # generate useful force through stroke reversal, when U is small.
        #
        # Sign: rotating a strip by +omega about s_hat turns c toward n, and
        # with alpha = atan2(v.n, v.c) that *lowers* the incidence --
        # d(alpha)/dt = -omega_s.  Kramer circulation adds lift when the wing
        # pitches nose-up (Sane & Dickinson 2002), so the force is along the
        # lift axis with -omega_s.  It was +omega_s until 2026-09-23, which
        # penalised exactly the pitch-reversal kinematics that make the term
        # worth having.
        f_rot = np.where(
            is_wing,
            -self.c_rot * rho * U * omega_s * p.chord**2 * p.dr,
            0.0,
        )
        F += f_rot[:, None] * lift_axis
        if live_inflow:
            # For the steps ahead: the lifting system's force and the flow it
            # sees, every `InducedFlow.UPDATE_EVERY` steps, integrated over them.
            if self._inflow.due():
                wing_any = bool(is_wing.any())
                self._inflow.update(
                    F[is_wing].sum(axis=0) if wing_any else np.zeros(3),
                    machine_flow(self.model, data, self.medium, t),
                    float(rho[is_wing].mean()) if wing_any else 0.0,
                    dt * InducedFlow.UPDATE_EVERY)
            self._inflow.tick()

        # --- added mass ----------------------------------------------------
        # For a flat strip the 2D added mass for normal acceleration is
        # rho * pi * c^2 / 4 per unit span; a bluff element uses its displaced
        # volume with Ca = 0.5.  In water a single wing strip of this machine
        # carries tens of kilograms of added mass -- several times the mass of
        # the whole vehicle.
        #
        # That ratio is exactly why this must NOT be applied as an external
        # force.  An explicit ``F = -d(m_a v)/dt`` term is a feedback loop whose
        # gain is m_added / m_body, so above unity it diverges within a few
        # steps: the classic added-mass instability of partitioned
        # fluid-structure coupling.  Applying it explicitly here produced NaN
        # accelerations after 1.3 s of simulated water time.
        #
        # Instead the added mass is folded into the *mass matrix*, which MuJoCo
        # inverts implicitly, so it is unconditionally stable no matter how far
        # the added mass exceeds the structural mass.  Folding it in is done by
        # `_publish_inertia`, which also rebuilds MuJoCo's derived constants
        # where the model needs it -- writing `body_mass` is not the same as
        # MuJoCo using it, and for a jointless machine it was not using it.  Two corrections come with
        # that: MuJoCo would otherwise apply gravity to the added mass (added
        # mass has inertia but no weight), and the translational term also has
        # to appear as rotational inertia about the body's CoM.
        # Bluff added mass is *anisotropic*, and it has to be: a flat body
        # accelerating broadside entrains far more fluid than the same body
        # accelerating edge-on, and treating them alike with a flat Ca = 0.5
        # told the search that a plate and a sphere of equal volume cost the
        # same to shake.  That erases the whole reason a fin is a fin.
        #
        # Directional coefficient from the element's own three extents,
        #
        #     Ca_i = 0.5 (e_j + e_k) / (2 e_i)
        #
        # which is exact for a sphere (0.5), within 18% of Lamb's result for a
        # disc moving normal to itself, and correctly small for a slender body
        # moving along its own axis.  The mass matrix takes a scalar, so what
        # goes in is the quadratic form of that diagonal tensor along the
        # instantaneous direction of motion -- the effective entrained mass for
        # the acceleration the body is actually undergoing.  It is rebuilt every
        # step, so as the body rotates its added mass changes with it.
        vn = np.einsum("ni,ni->n", v_rel, n_hat)
        e = np.maximum(p.ext_local, 1e-4)
        ca_axis = np.clip(
            0.5 * (e[:, [1, 2, 0]] + e[:, [2, 0, 1]]) / (2.0 * e), 0.05, 10.0
        )
        # Direction cosines in the element's own (span, chord, normal) frame,
        # from the same relative-velocity direction the drag used.  Computed
        # for every element: the wing branch below projects onto them too.
        dc = np.stack([
            np.einsum("ni,ni->n", d_full, s_hat),
            np.einsum("ni,ni->n", d_full, c_hat),
            np.einsum("ni,ni->n", d_full, n_hat),
        ], axis=1) ** 2
        moving = dc.sum(axis=1) > 1e-6
        ca_eff = np.einsum("ni,ni->n", dc, ca_axis)
        # A body momentarily at rest has no direction of motion to project onto;
        # fall back to the isotropic mean rather than to zero.
        ca_eff = np.where(moving, ca_eff, ca_axis.mean(axis=1))

        # A wing strip's added mass is a **tensor** and the default here is a
        # scalar: the plate's normal value `rho pi c^2/4 per unit span` applied
        # whichever way the strip accelerates.  Strip theory gives all three,
        #
        #     m_span = 0      m_chord = rho pi t^2/4 b      m_normal = rho pi c^2/4 b
        #
        # verified against the closed form at c/t = 10, 100 and 1000 in
        # `benchmarks/layers.py` layer 2 with no simulation in the chain.
        # `docs/MATH_AUDIT.md` **F-03**.
        #
        # The tensor is behind `wing_added_mass_tensor`, **on** since 2026-09-23.
        # Switching it on makes layer 2 hold (0.729 -> 8.3e-06) and takes a
        # gannet's wing added mass from 70.2 kg to 25.1 kg -- and the surplus
        # inertia the scalar carried had been what kept the *explicit* lift and
        # drag stable at dt = 0.004 (`experiments/wing_added_mass`).  That
        # needed an implicit treatment of those forces, not a coefficient, and
        # `ImplicitAeroDamping` is it.
        if self.wing_added_mass_tensor:
            t_wing = np.maximum(p.ext_local[:, 2], 1e-5)
            # `rho` is per element -- one straddling the free surface carries a
            # blended density -- so it joins `dr` in the column factor.  Writing
            # it as `rho * ... * p.dr[:, None]` broadcasts (N,) against (N,1)
            # into (N,N), which a single-panel benchmark does not catch.
            m_wing_axis = (rho * p.dr)[:, None] * (np.pi * 0.25) * np.stack([
                np.zeros(p.n),      # spanwise: a flat plate entrains nothing
                t_wing**2,          # chordwise
                p.chord**2,         # normal
            ], axis=1)
            m_wing = np.einsum("ni,ni->n", dc, m_wing_axis)
            # At rest the same fallback the bluff branch uses: the mean of the
            # three, not zero, and not the normal entry.
            m_wing = np.where(moving, m_wing, m_wing_axis.mean(axis=1))
        else:
            m_wing = rho * np.pi * p.chord**2 * 0.25 * p.dr

        m_add = np.where(
            is_wing,
            m_wing,
            ca_eff * rho * p.volume,
        ) * self.added_mass_scale

        m_body = np.zeros(self._nbody)
        np.add.at(m_body, p.body_id, m_add)
        self._publish_inertia(
            self._dry_mass + m_body,
            self._dry_inertia + (m_body * self._lever2)[:, None],
        )
        # The weight MuJoCo will apply to the entrained fluid is cancelled at
        # each body's *centre of mass*, where MuJoCo applies it -- see
        # `finish_bodies`.  It was added at every strip until 2026-09-23, which
        # also put a couple ``sum (r_i - com) x m_i g`` on every body: 22.8 N m
        # about the beetle's wing axis in water (MATH_AUDIT F-14).

        # The slamming rate term is also computed as a *diagnostic*: the
        # structural check needs to know the peak entry load.  The dynamics get
        # ``-m_a dv/dt`` through the varying mass matrix and ``-dm/dt v``
        # through `entrainment_reaction` below -- the mass matrix alone does not
        # supply the second half, whatever this comment said until 2026-09-30.
        m_s = slam_mass(m_add, rho, p.chord, p.dr, is_wing, self.added_mass_scale)
        if self._primed:
            slam = float(np.abs((m_s - self._prev_ma) / dt * vn).max())
        else:
            slam = 0.0
            self._primed = True
        self._prev_vn = vn.copy()
        self._prev_ma = m_s.copy()
        dmv = np.zeros(p.n)

        # Buoyancy: only the genuinely submerged portion, at true water density,
        # and only over the volume that is actually sealed rather than flooded.
        f_buoy = self.medium.water.rho * GRAVITY * p.volume_buoyant * subf
        F[:, 2] += f_buoy

        if self.cop_law is not None:
            # Rotation about the quarter chord (where v_elem is taken) drags
            # each chordwise element along s x (towards the leading edge);
            # integrated over z in [-0.75c, 0.25c]: z|z| -> -26/192 c^3,
            # |z|^3 -> 82/1024 c^4.  Coefficient: the plate's drag at 90 deg
            # (Wang et al. 2016 eq 18).
            ar = ar_eff
            c_rd = 2.0 * np.pi * ar / (2.0 + np.sqrt(ar * ar + 4.0))
            k_rd = np.where(is_wing, -0.5 * rho * c_rd * omega_s * np.abs(omega_s) * p.dr, 0.0)
            F += (k_rd * (-26.0 / 192.0) * p.chord**3)[:, None] * _cross3(s_hat, -c_hat)
            tau_rd = (k_rd * (82.0 / 1024.0) * p.chord**4)[:, None] * s_hat

        # --- accumulate to bodies -----------------------------------------
        # xfrc_applied takes a world-frame force at the body CoM plus a torque.
        # Summed per body first, unscaled, in panel order -- the batched path's
        # deterministic gather does exactly this -- and then `finish_bodies`
        # applies the machine's limiter and the weight cancellation.
        fmag = np.linalg.norm(F, axis=1)
        if self.implicit_damping:
            self._damping.apply(data, pos, p.body_id, strip_damping(
                q, p.area, L, D, rho, ar_eff, is_wing, self.lift_scale)
                if self._damping.due() else None)
        else:
            self._damping.clear(data)
        nb = self._nbody
        fb = np.zeros((nb, 6))
        arm = pos - xipos[p.body_id]
        np.add.at(fb[:, :3], p.body_id, F)
        np.add.at(fb[:, 3:], p.body_id, _cross3(arm, F))
        if self.cop_law is not None:
            # Lift and drag moved from the quarter chord to their centre of
            # pressure, measured from the edge the flow meets; c_hat is aft.
            x_cp = chordwise_cop(alpha, re, self.cop_law, arc, ar_eff, law)
            x_geo = np.where(rev, 1.0 - x_cp, x_cp)
            shift = np.where(is_wing, (x_geo - 0.25) * p.chord, 0.0)[:, None] * c_hat
            np.add.at(fb[:, 3:], p.body_id, _cross3(shift, F_circ) + tau_rd)
        if tau_cm is not None:
            np.add.at(fb[:, 3:], p.body_id, tau_cm)
        fsum_b = np.zeros(nb)
        np.add.at(fsum_b, p.body_id, fmag)
        weight = float(self._dry_mass.sum()) * GRAVITY + 1.0
        clamped = finish_bodies(fb, fsum_b, m_body, 60.0 * weight)
        if clamped:
            self.diag.clamped = True
        if self.entrainment and not self.quasi_static:
            # After the limiter, not inside it: this is not a fluid load the
            # quasi-steady model estimated but the momentum bookkeeping of the
            # mass matrix it just wrote, and by construction it cannot exceed
            # the body's own momentum.
            if self.entrainment == "wetting":
                if self._prev_rho is not None:
                    wetted = np.zeros(nb)
                    np.add.at(wetted, p.body_id,
                              np.maximum(1.0 - self._prev_rho / rho, 0.0) * m_add)
                    entrainment_reaction(fb, wetted, np.zeros(nb), self._lever2,
                                         vel, self.model.opt.timestep)
                self._prev_rho = rho.copy()
            elif self._prev_mbody is not None:
                entrainment_reaction(fb, m_body, self._prev_mbody, self._lever2,
                                     vel, self.model.opt.timestep)
            self._prev_mbody = m_body.copy()
        data.xfrc_applied[:] += fb

        # --- diagnostics ---------------------------------------------------
        d = self.diag
        d.lift = float(np.abs(L).sum())
        d.drag = float(np.abs(D).sum())
        d.buoyancy = float(f_buoy.sum())
        d.added_mass = float(m_body.sum())
        d.max_submerged = float(subf.max())
        d.mean_submerged = float(subf.mean())
        d.max_alpha = float(np.abs(alpha).max())
        d.max_dynamic_pressure = float(q.max())
        d.slam = slam

        if self.record_state:
            # Bound circulation, from Kutta-Joukowski: a strip carrying
            # L' = 0.5 * rho * U^2 * c * CL also satisfies L' = rho * U * Gamma,
            # so Gamma = 0.5 * CL * U * c.  The wake is shed from *this*, which
            # is what makes the flow picture derived from the forces in use
            # rather than drawn alongside them.
            self.last_state = {
                "gamma": 0.5 * cl * U * p.chord,
                "pos": pos.copy(),
                "chord": p.chord,
                "dr": p.dr,
                "kind": p.kind,
                "span_axis": s_hat.copy(),
                "chord_axis": c_hat.copy(),
                "normal_axis": n_hat.copy(),
                "alpha": alpha.copy(),
                # Speed of the flow across each strip.  Recorded so a probe can
                # check the kinematics a strip was given against its hinge.
                "speed": U.copy(),
                # Direction cosines of the full relative flow in each
                # element's own (span, chord, normal) frame.  What the
                # added-mass tensor is projected onto, so a probe can ask
                # which way the fluid is actually being pushed.
                "flow_cosines": np.stack([
                    np.einsum("ni,ni->n", d_full, s_hat),
                    np.einsum("ni,ni->n", d_full, c_hat),
                    np.einsum("ni,ni->n", d_full, n_hat),
                ], axis=1),
                "submerged": subf.copy(),
                # Structural force: everything the member physically carries.
                #
                # The added-mass gravity compensation is deliberately removed.
                # It exists only to cancel the weight MuJoCo would otherwise
                # apply to entrained fluid, and it is not a load any spar
                # reacts.  Leaving it in is not a small error: a submerged wing
                # strip carries ~32 kg of added mass, so the compensation is
                # ~314 N per strip and it swamped the real aerodynamic load,
                # reporting 3500% structural utilisation for a machine that was
                # merely floating.
                "force": F - np.stack(
                    [np.zeros(p.n), np.zeros(p.n), m_add * GRAVITY], axis=1
                ),
                "q": q.copy(),
                "body_id": p.body_id,
                "flow_at": lambda xyz, _t=t: self.medium.flow_velocity(np.atleast_2d(xyz), _t),
            }
        return d

    # -------------------------------------------------------------- analysis

    def instantaneous_power(self, data) -> float:
        """Mechanical power the machine is currently putting into the fluid, W.

        Computed as the negative of the rate of work the fluid does on the
        machine.  Positive means the machine is spending energy on the fluid,
        which is what any propulsion must do.
        """
        import mujoco

        p = self.panels
        if p.n == 0:
            return 0.0
        power = 0.0
        vel6 = np.zeros(6)
        for b in np.unique(p.body_id):
            mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, int(b), vel6, 0)
            f = data.xfrc_applied[b]
            v_com = vel6[3:]  # already at xipos for mjOBJ_BODY
            power -= float(f[:3] @ v_com + f[3:] @ vel6[:3])
        return power


# On unless asked off (2026-12-19): 9,860 whole-`apply` comparisons bit-identical
# (`tests/test_fluid_jit.py`), 6.2x on one core.  ``DYTISCIDAE_FLUID_JIT=0``
# keeps the numpy path; without numba `use_compiled` returns False and it stays.
if __import__("os").environ.get("DYTISCIDAE_FLUID_JIT", "1") != "0":
    use_compiled(True)
