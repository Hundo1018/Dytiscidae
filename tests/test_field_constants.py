"""The generated table of the 3D field code's constants is what the code says, and no constant has come without a reason since it was written.

    PYTHONPATH=. python tests/test_field_constants.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "field_constants.py"), "check"], capture_output=True, text=True, cwd=ROOT)
    print((r.stdout + r.stderr).strip())
    if r.returncode:
        print("1 FAILED")
        return 1
    sys.path.insert(0, str(ROOT / "tools"))
    import field_constants as fc
    ok = fc.basis("the plan's bar (typed)") == "typed" and fc.basis("alcid, 12 cells, 2026-12-24") == "measured" and fc.basis("") == "none" and fc.basis("typed; RESULT_X.md has its error") == "measured"
    print("  [ok] a comment that says typed, one that cites a dated measurement and none at all are told apart" if ok else "  [FAIL] the classes of a comment")
    if not ok:
        print("1 FAILED")
        return 1
    seen = fc.older('a = f"{d["k"]} and {x}"\nb = f"{x!r} {d[\'k\']}"\nc = f"{f"{x}"}"\n')
    ok = seen == [(1, 9), (3, 7)] if sys.version_info >= (3, 12) else seen == []
    print("  [ok] an f-string that holds a string in its own quote is told (Python 3.11 on the hosted runner stops at it); one that holds the other quote is not" if ok else f"  [FAIL] f-strings an older Python does not read: {seen}")
    if not ok:
        print("1 FAILED")
        return 1
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "field_concerns.py"), "check"], capture_output=True, text=True, cwd=ROOT, env=dict(__import__("os").environ, PYTHONPATH=str(ROOT), MUJOCO_GL="disable"))
    ok = r.returncode == 0
    print("  [ok] no module types again a number the kernels' headers give (`layout3`)" if ok else "  [FAIL] a number of the kernels' headers is typed again in a module:\n" + r.stdout)
    if not ok:
        print("1 FAILED")
        return 1
    sys.path.insert(0, str(ROOT / "experiments" / "field"))
    import layout3
    try:
        layout3.take("flow3.h", "SN", "NOT_THERE")
        ok = False
    except KeyError:
        h = layout3.of("flow3.h")
        ok = h["K22"] == h["K11"] + 1 and h["X00"] == h["ACT"] + 15 and isinstance(h["OVER"], float)
    print("  [ok] a header's enums are counted on as C counts them, and a name it has not is an error" if ok else "  [FAIL] reading a header's numbers")
    if not ok:
        print("1 FAILED")
        return 1
    import contextlib
    import io
    import numpy as np
    import design3 as d3
    import starts3d as S
    view = all(d3.HOW[n] is d["drive"] and "stroke" not in d for n, d in S.STARTS.items())
    view = view and all({"shells", "drive", "measured", "table", "body"} <= set(d) and d3.start(n).name == n for n, d in S.STARTS.items())      # every entry is whole and builds
    import json
    import tempfile
    kept, F = d3.FITTED, json.loads(d3.FITTED.read_text())
    F["hawkmoth"]["of"] = d3.of("hawkmoth")                         # (a store whose hawkmoth was set for today's table and today's rule, whatever the real one holds)
    F["hawkmoth"]["root"] = {m: (d3.start("hawkmoth").root[m] * 1.1).tolist() for m in d3.MEDIA}
    F["hawkmoth"]["act"] = {m: d3.start("hawkmoth").act[m].tolist() for m in d3.MEDIA}
    d3.FITTED = Path(tempfile.mkdtemp()) / "fit.json"
    d3.FITTED.write_text(json.dumps(F))
    was, first = S.told("hawkmoth"), d3.fitted("hawkmoth")
    q = S.STARTS["hawkmoth"]["drive"]["strokes"]["air"][0]
    q["flap"] += 1                                                  # the table is changed: what was set in the flow for the old one is not this start's
    try:
        with contextlib.redirect_stderr(io.StringIO()) as said:
            changed, plain = d3.fitted("hawkmoth"), d3.start("hawkmoth")
        now = S.told("hawkmoth")
    finally:
        q["flap"] -= 1
    again = d3.fitted("hawkmoth")
    d3.FITTED = kept
    ok = (view and first.fit == "stored" and again.fit == "stored" and now != was and changed.fit == "table" and "another" in said.getvalue()
          and all(np.array_equal(changed.root[m], plain.root[m]) for m in d3.MEDIA) and not np.array_equal(first.root["air"], d3.start("hawkmoth").root["air"]))
    print("  [ok] a start's stroke stands in its own entry alone, and drives set in the flow for another table than today's are not used" if ok else f"  [FAIL] a start's entry and its stored drives: view {view}, {first.fit}, {changed.fit}, {again.fit}")
    if not ok:
        print("1 FAILED")
        return 1
    import os
    import trial3 as t3
    import record3
    os.environ["DYTISCIDAE_A_SWITCH_OF_THE_TEST"] = "7"
    try:
        r = record3.read_as(24, 0.1, type("B", (), dict(defines=("-DSHEETS=2", "-DSURF3_PLACED")))(), beats=3)
    finally:
        del os.environ["DYTISCIDAE_A_SWITCH_OF_THE_TEST"]
    ok = (r["cells"] == 24.0 and r["tip"] == 0.1 and r["beats"] == 3 and r["contact"] == record3.CONTACT and r["switches"]["env"].get("DYTISCIDAE_A_SWITCH_OF_THE_TEST") == "7"
          and r["switches"]["defines"] == ["-DSHEETS=2", "-DSURF3_PLACED"] and record3.read_as(12)["switches"]["defines"] is None)
    print("  [ok] how a number was read is recorded in one place, with every switch set from outside and what the kernel was built with" if ok else f"  [FAIL] the record of how a number was read: {r}")
    if not ok:
        print("1 FAILED")
        return 1
    import seen3
    off = {}
    for n, d in S.STARTS.items():                                   # each start's stroke plane, as its drive and its hinge make it, against its source's
        m = dict(d["measured"], **d["measured"].get("flight", {}))
        for j, q in enumerate(d["drive"]["strokes"]["air"]):
            if q["flap"] and "along" not in q and "plane" in m and n != "flyingfish":      # (the flying fish's 90 is assumed, and its fin is set on at 12 degrees)
                off[n, j] = round(seen3.seen(d3.start(n), "air", j)["plane"] - m["plane"], 1)
    ok = len(off) >= 8 and max(abs(v) for v in off.values()) < 5.0
    print("  [ok] every start's stroke plane stands to the level as its source gives it, within 5 degrees" if ok else f"  [FAIL] stroke planes against their sources, degrees off: {off}")
    if not ok:
        print("1 FAILED")
        return 1
    print("all field-constant checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
