"""Every number written into the 3D field code, wherever it stands: counts by where, and the list.

    PYTHONPATH=. python tools/field_numbers.py            # the counts
    PYTHONPATH=. python tools/field_numbers.py list       # every number with its file, where it stands and its line

`tools/field_constants.py` tables the module-level constants and takes a dictionary for one.  This looks further (the user, 2026-12-30:
a number measured once and then written in is as fixed as a typed one, and there are many): the numbers inside those dictionaries and
tuples, the numbers written inside functions, and the numbers of the two kernels.  A number is left out when it is 0, 1, 2, -1 or a half,
when it is a subscript, a slice, an axis, a shape or a count handed to `range`, or the power or root of a formula: those are not chosen.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELD = ROOT / "experiments" / "field"
PLAIN = {0, 1, 2, -1, 0.5}
NOT_CHOSEN = {"range", "zeros", "ones", "reshape", "arange", "round", "axis", "full", "empty", "len", "exit", "print", "split", "int", "float"}
KERNELS = ("flow3.h", "surf3.h", "cross3.h")


def numbers(tree):
    """[(line, value)] of a tree's numbers that could have been chosen."""
    skip = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Subscript):
            skip.update(id(c) for c in ast.walk(n.slice))
        elif isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) in NOT_CHOSEN:
            skip.update(id(c) for a in n.args for c in ast.walk(a))
        elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow):
            skip.update(id(c) for c in ast.walk(n.right))
        elif isinstance(n, ast.keyword) and n.arg in ("axis", "ndmin", "indent", "dpi", "fontsize", "lw", "figsize"):
            skip.update(id(c) for c in ast.walk(n.value))
    return [(n.lineno, n.value) for n in ast.walk(tree) if isinstance(n, ast.Constant) and type(n.value) in (int, float) and id(n) not in skip and n.value not in PLAIN]


def of_file(path):
    """{"constant": [...], "inside": [...]}: the numbers of a file's module-level constants (a dictionary's or a tuple's each counted), and
    those written inside its functions; each (line, where, value)."""
    tree = ast.parse(path.read_text())
    out = dict(constant=[], inside=[])
    for node in tree.body:
        if isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) and t.id.isupper() for t in node.targets):
            out["constant"] += [(line, node.targets[0].id, v) for line, v in numbers(node.value)]
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            for f in ast.walk(node):
                if isinstance(f, ast.FunctionDef):
                    own = [c for b in f.body for c in ast.walk(b) if not isinstance(c, ast.FunctionDef)]
                    wrap = ast.Module(body=[b for b in f.body if not isinstance(b, (ast.FunctionDef, ast.ClassDef))], type_ignores=[])
                    out["inside"] += [(line, f.name, v) for line, v in numbers(wrap)] + [(d.lineno, f.name + "()", d.value) for d in f.args.defaults + [k for k in f.args.kw_defaults if k] if isinstance(d, ast.Constant) and type(d.value) in (int, float) and d.value not in PLAIN]
    out["inside"] = sorted(set(out["inside"]))
    return out


def of_kernel(path):
    """[(line, where, value)] of a kernel's numbers: decimal numbers with a point or an exponent that are not 0, 1, 2 or a half."""
    out = []
    for i, line in enumerate(path.read_text().split("\n"), 1):
        code = line.split("//")[0]
        for m in re.finditer(r"(?<![\w.])(\d+\.\d*(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)f?\b", code):
            if float(m.group(1)) not in PLAIN:
                out.append((i, "kernel", float(m.group(1))))
    return out


def everything():
    rows = []
    for p in sorted(FIELD.glob("*3.py")):
        got = of_file(p)
        rows += [(p.name, "constant", *r) for r in got["constant"]] + [(p.name, "inside", *r) for r in got["inside"]]
    for name in KERNELS:
        rows += [(name, "kernel", *r) for r in of_kernel(FIELD / name)]
    return rows


if __name__ == "__main__":
    rows = everything()
    if sys.argv[1:] == ["list"]:
        for f, kind, line, where, v in rows:
            print(f"{f}:{line}\t{kind}\t{where}\t{v}")
    else:
        for kind in ("constant", "inside", "kernel"):
            mine = [r for r in rows if r[1] == kind]
            print(f"{kind:9s} {len(mine):5d} numbers in {len({(r[0], r[3]) for r in mine}):4d} places of {len({r[0] for r in mine}):3d} files")
        print(f"{'all':9s} {len(rows):5d}")
