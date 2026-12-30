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
    print("all field-constant checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
