"""What a held machine's drives do against what they give the fluid, beat by beat (RESULT_OWED3.md).

    python experiments/field/work3.py START CELLS vacuum,air BEATS
"""
import sys

import numpy as np  # noqa: F401

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import trial3 as t3, evaluate3 as e3


def main():
    name = sys.argv[1]
    b = t3.ready(sheets=2)
    D = t3.begin(name, best=True)
    CELLS = float(sys.argv[2]); box = t3.reach([D], "air", b, CELLS)
    for mode in sys.argv[3].split(","):
        L, o, ax = e3.nest(box[0, 0] - 1, box[0, 1] + 1, D.kind, grow=((4 * CELLS / 12, 4 * CELLS / 12), (18 * CELLS / 12, 18 * CELLS / 12)))
        R = e3.Run([(D, "air")], CELLS, L, o, ax, b)
        T = int(R.T[0])
        print(mode, "per beat: drive work net, positive, work on the fluid, damp/other: (net - fluid)/net", flush=True)
        for k in range(int(sys.argv[4])):
            if mode == "vacuum":
                R.B.dry(T); o_ = R.B.read()[0]
            else:
                n0 = len(R.log); R.to(R.own(0, k + 1)); o_ = sum(R.log[n0:])[0]
            net, pos, fl = o_[:-1, 1].sum(), o_[:-1, 0].sum(), o_[:-1, 9].sum()
            print(f"   beat {k + 1}: {net:.5f} {pos:.5f} {fl:.5f}  {(net - fl) / net if net else float('nan'):+.4f}", flush=True)


if __name__ == "__main__":
    main()
