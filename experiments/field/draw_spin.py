"""A film of the rotor start held in place and turned by its own flapping (`spin3.turned`, ``looks``): its two wings' points seen from
above, and from the side by an eye that turns with it (each point's distance from the axis and its height, so the flapping shows whatever way the wings lie).  The second wing is the first turned half round the axis, as the solver has it.

    python experiments/field/draw_spin.py OUT.mp4 LOOKS.npz [fps=24] [every=1]
"""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
from matplotlib.animation import FFMpegWriter                       # noqa: E402


def film(path, looks, fps=24, every=1):
    K = np.load(looks)
    S, t, T, o = K["shape"][:, 0], K["steps"], float(K["period"][0]), K["origin"]
    used = np.abs(S).sum(1, keepdims=True) > 0                      # (points past the sheet's own count are kept as nought)
    P = np.where(used, S - o[None, :, None], np.nan)                # about the axis
    Q = P * np.array([-1.0, -1.0, 1.0])[None, :, None]              # the other wing: half a turn about z
    span = float(np.nanmax(np.hypot(P[:, 0], P[:, 1]))) * 1.08
    high = float(np.nanmax(np.abs(P[:, 2]))) * 1.15
    # how far it has turned: the way its wing's points lie from the axis, seen from above, unwound
    az = np.unwrap(np.arctan2(np.nanmean(P[:, 1], 1), np.nanmean(P[:, 0], 1)))
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 5.0), gridspec_kw=dict(width_ratios=(1, 1)))
    for A, name in ((a, "from above"), (b, "from the side, by an eye turning with it")):
        A.set_aspect("equal"); A.set_xticks([]); A.set_yticks([]); A.set_title(name, loc="left", fontsize=10)
    a.set_xlim(-span, span); a.set_ylim(-span, span); b.set_xlim(-span, span); b.set_ylim(-0.75 * span, 0.75 * span)
    a.plot([0], [0], "+", color="0.3", ms=8); b.axvline(0.0, color="0.8", lw=0.8)
    a.add_patch(plt.Circle((0, 0), span / 1.08, fill=False, color="0.85", lw=0.8))
    one = [A.plot([], [], ".", ms=2.2, color="#1f5fa8")[0] for A in (a, b)]
    two = [A.plot([], [], ".", ms=2.2, color="#b8651b")[0] for A in (a, b)]
    note = fig.text(0.5, 0.03, "", ha="center", fontsize=10)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.09, wspace=0.04)
    w = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "24"])
    with w.saving(fig, str(path), dpi=110):
        for i in range(0, len(t), every):
            for wing, dots, side in ((P, one, 1.0), (Q, two, -1.0)):
                dots[0].set_data(wing[i, 0], wing[i, 1]); dots[1].set_data(np.hypot(wing[i, 0], wing[i, 1]) * side, wing[i, 2])
            note.set_text(f"beat {t[i] / T:5.1f}    turned {(az[i] - az[0]) / (2 * np.pi):+.2f} of a turn in all")
            w.grab_frame()
    plt.close(fig)
    return float((az[-1] - az[0]) / (2 * np.pi))


if __name__ == "__main__":
    k = dict(a.split("=", 1) for a in sys.argv[3:])
    print("turned in all:", round(film(sys.argv[1], sys.argv[2], int(k.get("fps", 24)), int(k.get("every", 1))), 3), "turns")
