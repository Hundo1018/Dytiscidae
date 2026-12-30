"""Every number written into the 3D field code, wherever it stands: counts by where, and the list.

    PYTHONPATH=. python tools/field_numbers.py            # the counts
    PYTHONPATH=. python tools/field_numbers.py kinds      # how many of each kind, and how many are placed by their file alone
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


# What kind of number each is, by where it stands (the user, 2026-12-30: find them, then deal with each kind by a method that fits it).
#   score     a scale or weight by which readings are made into one worth       -> set from the designs read so far, every round
#   read      how long something is run or read, and when it counts as settled  -> a stopping rule on the series itself
#   bar       how far two numbers may stand apart to count as the same          -> the scatter of a run made twice with a nudge
#   nudge     how hard a machine is pushed or told, to see what it does         -> sized by the machine's own answer over its own scatter
#   search    how the search spends its designs and where it looks              -> by what each choice has brought so far
#   numeric   grids, steps, caps and fitted factors of the solvers              -> held against a finer run or a known answer as the search goes
#   physical  what the machines and the world are taken to be                   -> not a statistic: the ranking is read again with it changed
#   given     a guard against dividing by nothing, a unit, a seed, a picture    -> nothing to decide
# A place not named below takes its file's kind and is counted as not yet looked at.
GUARD = lambda v: abs(v) <= 1e-5 or abs(v) >= 1e8
GRID = {12, 16, 24, 32, 48, 72, 96}
FILES = dict(trial3="read", evolve3="search", observe3="search", evaluate3="numeric", whole3="numeric", measure3="bar", design3="physical", genome3="search", machine3="numeric",
             flow3="numeric", surf3="numeric", cross3="numeric", known3="given", attitude3="nudge", audit3="given", first3="read", shell3="numeric", starts3="physical", draw3="given")
PLACES = {
    "trial3.py": dict(HALF="score", STEEP="score", one="score", trial="score", counts="score", APART="nudge", FLOWN="nudge", SWUM="nudge", reach="nudge", strokes="nudge", glide="nudge",
                      BEATS="read", SURE="read", KEEP="read", LAND="read", steady="read", landed="read", flown="read", swum="read", REPEATS="bar", SETTLED="bar", read="bar", five="bar",
                      LANES="search", groups="search", SURFACE="numeric", fits="numeric", ready="numeric", ashore="numeric", stroke="given", git="given", made="given", send="given",
                      wings="physical", carry="given", weight="given", let="given", on="read", high="bar", apart="read"),
    "evolve3.py": dict(SCATTER="bar", PAIRS="bar", odd_ones="bar", SETTLE="read", STOPS="search", cut="score", mix="score", shore_bars="bar", bar="bar", one="given", tell_shore="given",
                       halts="given", logs="given", _root="given"),
    "observe3.py": dict(SURE="bar", GROWN="read", SAME="read", PHASES="numeric", picture="given", seconds_on_card="given", skin_of="numeric", gain="bar", fitted="bar", made_run="given",
                        made_slope="given", made_trial="given", pilot="given", rates="bar", tell="score", observe="numeric", observed="numeric"),
    "measure3.py": dict(HELD="numeric", SOLVED="numeric", CLOCKED="given"),
    "whole3.py": dict(TENFOLD="bar", inertia="given"),
    "evaluate3.py": dict(HOLD="numeric", __init__="physical"),
    "design3.py": dict(RIM="numeric", BACK="numeric", FADE="numeric", CAPPED="numeric"),
    "machine3.py": dict(SKIN="numeric", EDGE="numeric", ENDS="numeric"),
    "genome3.py": dict(THIN="physical"),
}


def kind(f, where, v):
    """(kind, looked at) of a number."""
    if GUARD(v):
        return "given", True
    name = where.rstrip("()")
    mine = PLACES.get(f, {})
    if name in mine:
        return mine[name], True
    if where.endswith("()") and v in GRID:
        return "numeric", True                                   # a default grid or count of beats' cells
    return FILES.get(f.split(".")[0], "given" if f.endswith(".h") else "numeric"), f.endswith(".h") and False


if __name__ == "__main__":
    rows = everything()
    if sys.argv[1:] == ["kinds"]:
        got = {}
        for f, _, line, where, v in rows:
            k, seen = kind(f, where, v)
            got.setdefault(k, [0, 0])[0 if seen else 1] += 1
        print(f"{'kind':9s} {'looked at':>10s} {'by its file only':>17s}")
        for k in ("score", "read", "bar", "nudge", "search", "numeric", "physical", "given"):
            a, b = got.get(k, [0, 0])
            print(f"{k:9s} {a:10d} {b:17d}")
        print(f"{'all':9s} {sum(v[0] for v in got.values()):10d} {sum(v[1] for v in got.values()):17d}")
    elif sys.argv[1:] == ["list"]:
        for f, kind, line, where, v in rows:
            print(f"{f}:{line}\t{kind}\t{where}\t{v}")
    else:
        for kind in ("constant", "inside", "kernel"):
            mine = [r for r in rows if r[1] == kind]
            print(f"{kind:9s} {len(mine):5d} numbers in {len({(r[0], r[3]) for r in mine}):4d} places of {len({r[0] for r in mine}):3d} files")
        print(f"{'all':9s} {len(rows):5d}")
